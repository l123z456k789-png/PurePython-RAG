# -*- coding: utf-8 -*-
"""RAG 编排：检索 -> 门控 -> （必要时）DeepSeek 生成。

门控失败时严格不调用生成器；生成器采用懒加载，未配置 DEEPSEEK_API_KEY
时仍可启动并执行 retrieval_only 检索/门控。流式接口先返回检索元数据，
再由调用方消费文本增量。
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

from steelrag import config
from steelrag.rag.gate import evaluate_gate
from steelrag.rag.generator import AnswerGenerator, GenerationStream
from steelrag.rag.retriever import RetrievalResult, Retriever
from steelrag.types import (
    AnswerResult,
    Citation,
    GateDecision,
    Timings,
    TokenUsage,
)

REFUSAL_ANSWER = (
    "检索片段不足以支撑对该问题的可靠回答。为避免编造钢材牌号、成分、"
    "性能数值或财务数据，本次已拒绝生成。\n\n"
    "建议：换用更贴近已入库文档的问法，或先补充相关标准/手册/报告后再问。"
)


@dataclass
class StreamedAnswer:
    """流式回答句柄：先携带检索/门控元数据，再提供文本增量。"""

    result: AnswerResult
    text_stream: Iterator[str]
    generation_stream: GenerationStream | None = None
    started_at: float = 0.0

    def finish(self) -> AnswerResult:
        """在 text_stream 消费完毕后补齐 answer/usage/timings。"""

        if self.generation_stream is None:
            self.result.timings.total_ms = (
                time.perf_counter() - self.started_at
            ) * 1000
            return self.result

        generation = self.generation_stream.result
        if generation is None:
            raise RuntimeError("流式生成尚未完成，请先消费 text_stream。")

        self.result.answer = generation.content
        self.result.usage = generation.usage
        self.result.prompt_chars = generation.prompt_chars
        self.result.model = generation.model
        self.result.timings.llm_ms = generation.llm_ms
        self.result.timings.total_ms = (
            time.perf_counter() - self.started_at
        ) * 1000
        return self.result


class RAGEngine:
    def __init__(
        self,
        retriever: Retriever | None = None,
        generator: AnswerGenerator | None = None,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        collection_name: str | None = None,
        v2: bool = True,
        rerank: bool = True,
        diversity: bool = True,
        rerank_threshold: float | None = None,
    ) -> None:
        self.v2 = bool(v2)
        self.rerank = bool(rerank)
        self.diversity = bool(diversity)
        self.retriever = retriever or Retriever(
            collection_name=collection_name,
            enable_hybrid=self.v2,
            enable_rerank=self.v2 and self.rerank,
            enable_diversity=self.v2 and self.diversity,
        )
        # 懒加载：构造引擎时不读取 DEEPSEEK_API_KEY，仅检索/OOD 拦截可正常启动。
        self._generator = generator
        self.top_k = int(top_k or config.TOP_K)
        if threshold is None:
            self.threshold = (
                config.SIMILARITY_THRESHOLD
                if self.v2
                else config.V1_SIMILARITY_THRESHOLD
            )
        else:
            self.threshold = float(threshold)
        self.rerank_threshold = (
            config.RERANK_THRESHOLD
            if rerank_threshold is None
            else float(rerank_threshold)
        )

    @property
    def generator(self) -> AnswerGenerator:
        if self._generator is None:
            try:
                self._generator = AnswerGenerator()
            except Exception as exc:  # noqa: BLE001 - 缺 Key 时给出可操作提示
                raise RuntimeError(
                    "AnswerGenerator 初始化失败（请检查 DEEPSEEK_API_KEY）。"
                    "如需零生成费用，请使用 retrieval_only=True 仅检索。"
                ) from exc
        return self._generator

    @generator.setter
    def generator(self, value: AnswerGenerator | None) -> None:
        self._generator = value

    def _prepare(
        self,
        question: str,
        *,
        top_k: int | None,
        threshold: float | None,
        extra_index=None,
    ) -> tuple[RetrievalResult, GateDecision, list[Citation], AnswerResult, float]:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空。")

        total_started = time.perf_counter()
        k = int(top_k or self.top_k)
        limit = self.threshold if threshold is None else float(threshold)

        retrieval_kwargs: dict = {"top_k": k}
        if extra_index is not None:
            retrieval_kwargs["extra_index"] = extra_index
        if hasattr(self.retriever, "retrieve_with_options"):
            retrieval = self.retriever.retrieve_with_options(
                question,
                vector_threshold=limit,
                **retrieval_kwargs,
            )
        else:
            retrieval = self.retriever.retrieve(question, **retrieval_kwargs)

        gate: GateDecision = evaluate_gate(
            retrieval.chunks,
            threshold=limit,
            rerank_threshold=self.rerank_threshold,
            vector_top1=retrieval.vector_top1,
            rerank_top1=retrieval.rerank_top1,
            rerank_applied=retrieval.rerank_applied,
        )
        citations = [
            Citation(
                index=index,
                doc_name=chunk.doc_name,
                heading_path=chunk.heading_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                similarity=chunk.similarity,
                chunk_type=chunk.chunk_type,
            )
            for index, chunk in enumerate(retrieval.chunks, 1)
        ]
        total_ms = (time.perf_counter() - total_started) * 1000
        result = AnswerResult(
            question=question,
            answer="" if gate.grounded else REFUSAL_ANSWER,
            grounded=gate.grounded,
            gate=gate,
            citations=citations,
            retrieved=retrieval.chunks,
            timings=Timings(
                embed_ms=retrieval.embed_ms,
                retrieve_ms=retrieval.retrieve_ms,
                llm_ms=0.0,
                total_ms=total_ms,
            ),
            usage=TokenUsage(),
            prompt_chars=0,
            model="",
            rerank_fallback=bool(
                getattr(retrieval, "rerank_fallback", False)
            ),
            rerank_error=getattr(retrieval, "rerank_error", None),
        )
        return retrieval, gate, citations, result, total_started

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        retrieval_only: bool = False,
        extra_index=None,
    ) -> AnswerResult:
        """检索 + 门控 +（可选）生成。

        ``retrieval_only=True`` 时跳过生成器，直接返回证据与打分；
        ``extra_index`` 用于把网页端临时上传文档并入检索。
        """

        retrieval, gate, _citations, result, started = self._prepare(
            question,
            top_k=top_k,
            threshold=threshold,
            extra_index=extra_index,
        )
        result.retrieval_only = bool(retrieval_only)
        if retrieval_only or not gate.grounded:
            result.timings.total_ms = (
                time.perf_counter() - started
            ) * 1000
            return result

        generation = self.generator.generate(result.question, retrieval.chunks)
        result.answer = generation.content
        result.usage = generation.usage
        result.prompt_chars = generation.prompt_chars
        result.model = generation.model
        result.timings.llm_ms = generation.llm_ms
        result.timings.total_ms = (
            time.perf_counter() - started
        ) * 1000
        return result

    def ask_stream(
        self,
        question: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        retrieval_only: bool = False,
        extra_index=None,
    ) -> StreamedAnswer:
        """先完成检索/门控并返回元数据，再逐段产出生成文本。

        用法：
            streamed = engine.ask_stream(question)
            render_status(streamed.result)      # 检索/门控元数据已可用
            answer = st.write_stream(streamed.text_stream)
            final = streamed.finish()           # 补齐 usage / timings
        """

        retrieval, gate, _citations, result, started = self._prepare(
            question,
            top_k=top_k,
            threshold=threshold,
            extra_index=extra_index,
        )
        result.retrieval_only = bool(retrieval_only)
        if retrieval_only or not gate.grounded:
            return StreamedAnswer(
                result=result,
                text_stream=iter(()),
                generation_stream=None,
                started_at=started,
            )

        generation_stream = self.generator.stream_generate(
            result.question, retrieval.chunks
        )
        return StreamedAnswer(
            result=result,
            text_stream=iter(generation_stream),
            generation_stream=generation_stream,
            started_at=started,
        )
