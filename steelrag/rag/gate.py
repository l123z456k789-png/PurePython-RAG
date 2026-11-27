# -*- coding: utf-8 -*-
"""双层置信度拒答门控（V2）。

Tier-1：向量粗召回最高相似度 < SIMILARITY_THRESHOLD（默认 0.60）直接拒答，
        不调用 Reranker/LLM。
Tier-2：通过 Tier-1 后，若精排 Top-1 < RERANK_THRESHOLD（默认 0.15）拒答。
V1 调用方不传 rerank_applied，行为与旧版单层阈值一致。
"""

from __future__ import annotations

from steelrag import config
from steelrag.types import GateDecision, RetrievedChunk


def _vector_top(chunks: list[RetrievedChunk]) -> float:
    return max(
        (
            chunk.vector_score
            if chunk.vector_score is not None
            else chunk.similarity
            for chunk in chunks
        ),
        default=0.0,
    )


def _rerank_top(chunks: list[RetrievedChunk]) -> float | None:
    values = [
        chunk.rerank_score
        for chunk in chunks
        if chunk.rerank_score is not None
    ]
    return max(values) if values else None


def evaluate_gate(
    chunks: list[RetrievedChunk],
    threshold: float | None = None,
    *,
    rerank_threshold: float | None = None,
    vector_top1: float | None = None,
    rerank_top1: float | None = None,
    rerank_applied: bool = False,
) -> GateDecision:
    limit = config.SIMILARITY_THRESHOLD if threshold is None else float(threshold)
    vector_top = (
        float(vector_top1) if vector_top1 is not None else _vector_top(chunks)
    )

    if not chunks:
        return GateDecision(
            grounded=False,
            top_similarity=0.0,
            threshold=limit,
            reason="检索结果为空，无法提供可溯源依据",
            stage="REJECT_VECTOR",
            vector_top1=0.0,
            rerank_applied=False,
        )

    if vector_top < limit:
        return GateDecision(
            grounded=False,
            top_similarity=vector_top,
            threshold=limit,
            reason=(
                f"Tier-1 向量最高相似度 {vector_top:.4f} 低于阈值 {limit:.2f}，"
                "证据置信度不足，已跳过 Reranker/LLM 调用"
            ),
            stage="REJECT_VECTOR",
            vector_top1=vector_top,
            rerank_applied=False,
        )

    rerank_limit = (
        config.RERANK_THRESHOLD
        if rerank_threshold is None
        else float(rerank_threshold)
    )
    rerank_top = (
        float(rerank_top1)
        if rerank_top1 is not None
        else _rerank_top(chunks)
    )

    if rerank_applied and rerank_top is not None and rerank_top < rerank_limit:
        return GateDecision(
            grounded=False,
            top_similarity=vector_top,
            threshold=limit,
            reason=(
                f"Tier-1 通过（vector {vector_top:.4f} >= {limit:.2f}），"
                f"但 Tier-2 精排 Top-1 {rerank_top:.4f} 低于阈值 "
                f"{rerank_limit:.2f}，已跳过 LLM 调用"
            ),
            stage="REJECT_RERANK",
            vector_top1=vector_top,
            rerank_top1=rerank_top,
            rerank_threshold=rerank_limit,
            rerank_applied=True,
        )

    rerank_text = (
        f"；精排 Top-1 {rerank_top:.4f} >= {rerank_limit:.2f}"
        if rerank_applied and rerank_top is not None
        else ""
    )
    return GateDecision(
        grounded=True,
        top_similarity=vector_top,
        threshold=limit,
        reason=(
            f"Tier-1 通过（vector {vector_top:.4f} >= {limit:.2f}）"
            f"{rerank_text}，允许生成"
        ),
        stage="PASS",
        vector_top1=vector_top,
        rerank_top1=rerank_top,
        rerank_threshold=rerank_limit if rerank_applied else None,
        rerank_applied=rerank_applied,
    )
