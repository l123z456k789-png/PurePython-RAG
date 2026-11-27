# -*- coding: utf-8 -*-
"""DeepSeek 生成器：一次问答只调用一次 chat.completions。

记录 prompt/completion tokens、缓存命中 token（如接口返回）与 LLM 耗时。
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from steelrag import config
from steelrag.clients import get_deepseek_client
from steelrag.rag.prompt import build_messages, prompt_char_count
from steelrag.types import RetrievedChunk, TokenUsage


@dataclass
class GenerationResult:
    content: str
    usage: TokenUsage
    llm_ms: float
    prompt_chars: int
    model: str


def _is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError),
    ):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def _extract_usage(usage_obj) -> TokenUsage:
    if usage_obj is None:
        return TokenUsage()
    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(
        getattr(usage_obj, "total_tokens", prompt_tokens + completion_tokens)
        or (prompt_tokens + completion_tokens)
    )
    cached_tokens = int(getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0)
    if not cached_tokens:
        details = getattr(usage_obj, "prompt_tokens_details", None)
        cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
    if not cached_tokens:
        extra = getattr(usage_obj, "model_extra", None) or {}
        cached_tokens = int(extra.get("prompt_cache_hit_tokens", 0) or 0)
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        cached_prompt_tokens=cached_tokens,
    )


class AnswerGenerator:
    def __init__(self, client=None, *, model: str | None = None, max_retries: int = 2):
        self.client = client or get_deepseek_client()
        self.model = model or config.CHAT_MODEL
        self.max_retries = max(0, max_retries)

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        messages = build_messages(question, chunks)
        prompt_chars = prompt_char_count(messages)

        started = time.perf_counter()
        last_error: Exception | None = None
        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=config.CHAT_TEMPERATURE,
                    max_tokens=config.CHAT_MAX_TOKENS,
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt >= self.max_retries or not _is_retryable(exc):
                    raise
                delay = 1.5 * (2 ** attempt)
                print(
                    f"[WARN] DeepSeek 请求失败（{type(exc).__name__}），"
                    f"{delay:.1f}s 后重试：{exc}"
                )
                time.sleep(delay)
        llm_ms = (time.perf_counter() - started) * 1000
        if response is None:
            raise RuntimeError(f"DeepSeek 调用失败：{last_error}")

        if not response.choices:
            raise RuntimeError("DeepSeek 返回空 choices")
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError("DeepSeek 返回空内容")

        return GenerationResult(
            content=content,
            usage=_extract_usage(response.usage),
            llm_ms=llm_ms,
            prompt_chars=prompt_chars,
            model=self.model,
        )

    def stream_generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> "GenerationStream":
        """返回可迭代的流式生成器；迭代结束后 ``.result`` 可用。"""

        return GenerationStream(self, question, chunks)


class GenerationStream:
    """DeepSeek ``stream=True`` 的文本增量迭代器。

    - 只允许迭代一次；
    - 首个 token 之前失败可按既有策略重试；
    - 已输出部分文本后失败会直接抛错，避免重复输出；
    - 迭代完成后 ``result`` 含完整文本、usage 与耗时。
    """

    def __init__(
        self,
        generator: AnswerGenerator,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> None:
        self._generator = generator
        self._question = question
        self._chunks = chunks
        self._content_parts: list[str] = []
        self._started = False
        self.result: GenerationResult | None = None

    def __iter__(self) -> Iterator[str]:
        if self._started:
            raise RuntimeError("GenerationStream 只能迭代一次。")
        self._started = True
        yield from self._run()

    def _run(self) -> Iterator[str]:
        messages = build_messages(self._question, self._chunks)
        prompt_chars = prompt_char_count(messages)
        started = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(self._generator.max_retries + 1):
            try:
                stream = self._generator.client.chat.completions.create(
                    model=self._generator.model,
                    messages=messages,
                    temperature=config.CHAT_TEMPERATURE,
                    max_tokens=config.CHAT_MAX_TOKENS,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                usage_obj = None
                for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        usage_obj = chunk_usage
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    content = (
                        getattr(delta, "content", None)
                        if delta is not None
                        else None
                    )
                    if content:
                        self._content_parts.append(str(content))
                        yield str(content)

                content = "".join(self._content_parts).strip()
                if not content:
                    raise RuntimeError("DeepSeek 流式返回空内容")
                self.result = GenerationResult(
                    content=content,
                    usage=_extract_usage(usage_obj),
                    llm_ms=(time.perf_counter() - started) * 1000,
                    prompt_chars=prompt_chars,
                    model=self._generator.model,
                )
                return
            except Exception as exc:
                last_error = exc
                if self._content_parts:
                    raise RuntimeError(
                        "流式生成中断（已输出部分文本，无法自动重试）："
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                if (
                    attempt >= self._generator.max_retries
                    or not _is_retryable(exc)
                ):
                    raise
                delay = 1.5 * (2 ** attempt)
                print(
                    f"[WARN] DeepSeek 流式请求失败（{type(exc).__name__}），"
                    f"{delay:.1f}s 后重试：{exc}"
                )
                time.sleep(delay)

        if last_error is not None:
            raise last_error
        raise RuntimeError("DeepSeek 流式调用失败")
