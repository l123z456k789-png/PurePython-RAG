# -*- coding: utf-8 -*-
"""硅基流动 BAAI/bge-m3 批量向量化。

工程要点：
- 小批次请求（默认 16），单批疑似超限时自动对半降批并重试。
- 429 / 超时 / 连接错误 / 5xx 使用指数退避。
- 每个向量严格校验 1024 维，发现异常立即中止，避免脏向量入库。
"""

from __future__ import annotations

import time
from typing import Callable

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from steelrag import config
from steelrag.clients import get_siliconflow_client

ProgressCallback = Callable[[int, int], None]


class EmbeddingError(RuntimeError):
    pass


def _status_code(exc: Exception) -> int | None:
    value = getattr(exc, "status_code", None)
    return int(value) if isinstance(value, int) else None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError),
    ):
        return True
    status = _status_code(exc)
    return status is not None and (status == 429 or status >= 500)


def _is_batch_too_large(exc: Exception) -> bool:
    if not isinstance(exc, BadRequestError):
        return False
    message = str(exc).lower()
    keywords = (
        "too large",
        "too long",
        "maximum",
        "max token",
        "batch size",
        "exceed",
        "limit",
        "payload",
        "input length",
        "context length",
    )
    return any(keyword in message for keyword in keywords)


class Embedder:
    def __init__(
        self,
        client=None,
        *,
        model: str | None = None,
        dimension: int | None = None,
        batch_size: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.client = client or get_siliconflow_client()
        self.model = model or config.EMBED_MODEL
        self.dimension = dimension or config.EMBED_DIM
        self.batch_size = max(1, batch_size or config.EMBED_BATCH_SIZE)
        self.max_retries = (
            config.EMBED_MAX_RETRIES if max_retries is None else max_retries
        )

    def embed_query(self, text: str) -> list[float]:
        vectors = self.embed_texts([text])
        return vectors[0]

    def embed_texts(
        self,
        texts: list[str],
        *,
        progress: ProgressCallback | None = None,
        label: str = "",
    ) -> list[list[float]]:
        if not texts:
            return []

        total = len(texts)
        vectors: list[list[float]] = []
        offset = 0
        batch_size = self.batch_size
        attempt = 0

        while offset < total:
            batch = texts[offset : offset + batch_size]
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                    encoding_format="float",
                )
                data = list(response.data or [])
                if len(data) != len(batch):
                    raise EmbeddingError(
                        f"Embedding 返回条数异常：请求 {len(batch)}，返回 {len(data)}"
                    )
                # 有的兼容接口不保证 data 顺序，用 index 排序更稳妥。
                if all(getattr(item, "index", None) is not None for item in data):
                    data.sort(key=lambda item: int(item.index))

                for item in data:
                    vector = item.embedding
                    if vector is None:
                        raise EmbeddingError("Embedding 返回了 None")
                    if isinstance(vector, str):
                        raise EmbeddingError(
                            "Embedding 返回 base64 字符串，期望 float 列表"
                        )
                    values = [float(value) for value in vector]
                    if len(values) != self.dimension:
                        raise EmbeddingError(
                            f"Embedding 维度异常：期望 {self.dimension}，实际 {len(values)}"
                        )
                    vectors.append(values)

                offset += len(batch)
                attempt = 0
                if progress:
                    progress(min(offset, total), total)
                continue
            except Exception as exc:
                if _is_batch_too_large(exc) and len(batch) > 1:
                    old_size = batch_size
                    batch_size = max(1, batch_size // 2)
                    print(
                        f"[WARN] Embedding 单批疑似超限，batch_size "
                        f"{old_size} -> {batch_size} 后重试：{exc}"
                    )
                    attempt = 0
                    continue

                if _is_retryable(exc) and attempt < self.max_retries:
                    attempt += 1
                    delay = config.EMBED_BACKOFF_BASE_SEC * (2 ** (attempt - 1))
                    print(
                        f"[WARN] Embedding 请求失败（{type(exc).__name__}），"
                        f"{delay:.1f}s 后第 {attempt}/{self.max_retries} 次重试：{exc}"
                    )
                    time.sleep(delay)
                    continue

                prefix = f"{label} " if label else ""
                raise EmbeddingError(
                    f"{prefix}Embedding 失败（已处理 {offset}/{total} 条，"
                    f"当前 batch_size={batch_size}）：{type(exc).__name__}: {exc}"
                ) from exc

        return vectors
