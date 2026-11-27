#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SteelRAG 阶段四：纯 Python 评测脚本（不依赖 Ragas/DeepEval/LangChain）。

复用 steelrag.rag 现有检索、门控与生成链路，对 data/eval/steel_eval.json
中的题目计算检索、门控、拒答、生成与性能指标，并输出 JSON + Markdown。

用法：
    python scripts/evaluate.py --collection steel_batch02 --tag v1_baseline
    python scripts/evaluate.py --collection steel_batch02 --tag v1_retrieval --retrieval-only
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from steelrag import config
from steelrag.ingest.pipeline import open_chroma_client
from steelrag.rag.engine import RAGEngine
from steelrag.rag.gate import evaluate_gate
from steelrag.rag.retriever import (
    Retriever,
    extract_standard_filter,
    extract_standard_filters,
)
from steelrag.types import RetrievedChunk

CATEGORIES = (
    "single_standard",
    "multi_doc_compare",
    "process_patent",
    "safety_eia",
    "ood_refusal",
)

REFUSAL_PATTERNS = (
    "未提供",
    "未提及",
    "未涉及",
    "未包含",
    "不包含",
    "无法回答",
    "无法确定",
    "无法对比",
    "无法获取",
    "无法判断",
    "不能回答",
    "没有相关",
    "没有提到",
    "没有提及",
    "未找到",
    "资料不足",
    "证据不足",
    "不足以",
    "未给出",
    "未收录",
    "未出现",
    "未能提供",
    "不在检索",
    "超出检索",
    "库内没有",
)

DASH_CHARS = "～~—–－−"


def normalize(text: str) -> str:
    """全角转半角、统一连接符、去空白，用于关键词命中判断。"""

    value = unicodedata.normalize("NFKC", str(text))
    # 源文档中部分公式保留 LaTeX 标记（如 0.75\text{-}0.85），先还原为纯文本。
    value = re.sub(r"\\text\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\[a-zA-Z]+", "", value)
    value = value.replace("$", "").replace("\\", "")
    value = value.replace("{", "").replace("}", "")
    for char in DASH_CHARS:
        value = value.replace(char, "-")
    value = re.sub(r"\s+", "", value)
    return value.lower()


def contains_keyword(text: str, keyword: str) -> bool:
    return normalize(keyword) in normalize(text)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def fmt_pct(value: float | None, numerator: int | None = None,
            denominator: int | None = None) -> str:
    if value is None:
        return "—"
    text = f"{value * 100:.1f}%"
    if numerator is not None and denominator is not None:
        text += f" ({numerator}/{denominator})"
    return text


def fmt_float(value: float | None, digits: int = 3) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def fmt_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} ms"


def detect_refusal(answer: str) -> tuple[bool, str]:
    if not answer:
        return False, ""
    for pattern in REFUSAL_PATTERNS:
        if pattern in answer:
            return True, pattern
    return False, ""


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[\d+\]", answer or ""))


def preview(text: str, limit: int = 180) -> str:
    return " ".join((text or "").split())[:limit]


def load_eval(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"评测集不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data.get("samples") if isinstance(data, dict) else data
    if not isinstance(samples, list) or not samples:
        raise ValueError("评测集缺少非空的 samples 列表。")
    return (data if isinstance(data, dict) else {}), samples


def collection_doc_names(collection_name: str) -> set[str]:
    client = open_chroma_client()
    collection = client.get_collection(collection_name)
    metadatas = collection.get(include=["metadatas"]).get("metadatas") or []
    return {str(meta.get("doc_name", "")) for meta in metadatas if meta}


def validate_samples(
    samples: list[dict[str, Any]],
    doc_names: set[str],
) -> list[str]:
    warnings: list[str] = []
    ids: list[str] = []
    for sample in samples:
        sample_id = str(sample.get("id", "")).strip()
        ids.append(sample_id)
        category = sample.get("category")
        should_refuse = bool(sample.get("should_refuse"))
        if category not in CATEGORIES:
            raise ValueError(f"{sample_id}: category 非法: {category!r}")
        if should_refuse != (category == "ood_refusal"):
            raise ValueError(f"{sample_id}: should_refuse 与 category 不一致。")
        for key in ("question", "reference_answer", "source_hint"):
            if not str(sample.get(key, "")).strip():
                raise ValueError(f"{sample_id}: 缺少 {key}。")
        expected_docs = sample.get("expected_docs") or []
        keywords = sample.get("expected_evidence_keywords") or []
        if should_refuse:
            if expected_docs or keywords:
                raise ValueError(f"{sample_id}: OOD 题必须留空 expected_docs/keywords。")
        else:
            if not expected_docs:
                raise ValueError(f"{sample_id}: 库内题缺少 expected_docs。")
            missing = sorted(set(expected_docs) - doc_names)
            if missing:
                raise ValueError(f"{sample_id}: 目标文档不在 collection 中: {missing}")
            if not 2 <= len(keywords) <= 4:
                raise ValueError(f"{sample_id}: expected_evidence_keywords 应为 2~4 个。")

    if len(ids) != len(set(ids)):
        raise ValueError("存在重复的题目 ID。")

    counts = Counter(str(s.get("category")) for s in samples)
    expected_counts = {
        "single_standard": 6,
        "multi_doc_compare": 4,
        "process_patent": 5,
        "safety_eia": 4,
        "ood_refusal": 5,
    }
    if dict(counts) != expected_counts:
        warnings.append(
            f"题型配额与阶段四约定不一致：当前 {dict(counts)}，"
            f"约定 {expected_counts}"
        )
    return warnings


def retrieval_metrics(
    chunks: list[RetrievedChunk],
    expected_docs: list[str],
    expected_keywords: list[str],
) -> dict[str, Any]:
    retrieved_docs = [chunk.doc_name for chunk in chunks]
    expected_set = set(expected_docs)
    hits = [rank for rank, doc in enumerate(retrieved_docs, 1) if doc in expected_set]

    if expected_docs:
        doc_hit: bool | None = bool(hits)
        full_doc_recall: bool | None = expected_set.issubset(set(retrieved_docs))
        mrr: float | None = (1.0 / hits[0]) if hits else 0.0
        missing_docs = sorted(expected_set - set(retrieved_docs))
    else:
        doc_hit = full_doc_recall = mrr = None
        missing_docs = []

    joined_text = "\n".join(chunk.text for chunk in chunks)
    if expected_keywords:
        matched = [keyword for keyword in expected_keywords
                   if contains_keyword(joined_text, keyword)]
        evidence_recall: float | None = len(matched) / len(expected_keywords)
        missing_keywords = [keyword for keyword in expected_keywords
                            if keyword not in matched]
    else:
        evidence_recall = None
        missing_keywords = []

    top1 = max((chunk.similarity for chunk in chunks), default=0.0)
    return {
        "top1_similarity": round(top1, 4),
        "doc_hit": doc_hit,
        "full_doc_recall": full_doc_recall,
        "mrr": None if mrr is None else round(mrr, 4),
        "evidence_keyword_recall": (
            None if evidence_recall is None else round(evidence_recall, 4)
        ),
        "missing_docs": missing_docs,
        "missing_keywords": missing_keywords,
    }


def evaluate_question(
    sample: dict[str, Any],
    *,
    retriever: Retriever,
    engine: RAGEngine | None,
    top_k: int,
    threshold: float,
    rerank_threshold: float,
    retrieval_only: bool,
) -> dict[str, Any]:
    question = str(sample["question"]).strip()
    expected_docs = list(sample.get("expected_docs") or [])
    expected_keywords = list(sample.get("expected_evidence_keywords") or [])
    standard_filter = extract_standard_filter(question)
    standard_filters_all = extract_standard_filters(question)

    started = time.perf_counter()
    error = ""
    result = None
    retrieval = None
    chunks: list[RetrievedChunk] = []
    gate = None
    generation: dict[str, Any] | None = None

    try:
        if retrieval_only:
            retrieval = (
                retriever.retrieve_with_options(
                    question, top_k=top_k, vector_threshold=threshold
                )
                if hasattr(retriever, "retrieve_with_options")
                else retriever.retrieve(question, top_k=top_k)
            )
            chunks = retrieval.chunks
            gate = evaluate_gate(
                chunks,
                threshold=threshold,
                rerank_threshold=rerank_threshold,
                vector_top1=retrieval.vector_top1,
                rerank_top1=retrieval.rerank_top1,
                rerank_applied=retrieval.rerank_applied,
            )
            timings = {
                "embed_ms": round(retrieval.embed_ms, 1),
                "retrieve_ms": round(retrieval.retrieve_ms, 1),
                "llm_ms": 0.0,
                "total_ms": round((time.perf_counter() - started) * 1000, 1),
                "rerank_ms": round(getattr(retrieval, "rerank_ms", 0.0), 1),
                "bm25_build_ms": round(getattr(retrieval, "bm25_build_ms", 0.0), 1),
            }
        else:
            if engine is None:
                raise RuntimeError("全链路模式未初始化 RAGEngine")
            result = engine.answer(question)
            chunks = result.retrieved
            gate = result.gate
            timings = {
                "embed_ms": round(result.timings.embed_ms, 1),
                "retrieve_ms": round(result.timings.retrieve_ms, 1),
                "llm_ms": round(result.timings.llm_ms, 1),
                "total_ms": round(result.timings.total_ms, 1),
                "rerank_ms": 0.0,
                "bm25_build_ms": 0.0,
            }
            if result.grounded:
                matched = [keyword for keyword in expected_keywords
                           if contains_keyword(result.answer, keyword)]
                coverage = (
                    len(matched) / len(expected_keywords)
                    if expected_keywords else None
                )
                generation = {
                    "called": True,
                    "answer": result.answer,
                    "answer_keyword_coverage": (
                        None if coverage is None else round(coverage, 4)
                    ),
                    "missing_answer_keywords": [
                        keyword for keyword in expected_keywords
                        if keyword not in matched
                    ],
                    "citation": has_citation(result.answer),
                    "prompt_chars": result.prompt_chars,
                    "model": result.model,
                    "tokens": {
                        "prompt": result.usage.prompt_tokens,
                        "completion": result.usage.completion_tokens,
                        "total": result.usage.total_tokens,
                    },
                    "cost_cny": round(result.cost_cny, 6),
                }
            else:
                generation = {
                    "called": False,
                    "answer": result.answer,
                    "answer_keyword_coverage": None,
                    "missing_answer_keywords": [],
                    "citation": False,
                    "prompt_chars": result.prompt_chars,
                    "model": result.model,
                    "tokens": {
                        "prompt": 0,
                        "completion": 0,
                        "total": 0,
                    },
                    "cost_cny": 0.0,
                }
    except Exception as exc:  # noqa: BLE001 - 单题失败不应中断整批评测
        error = f"{type(exc).__name__}: {exc}"
        timings = {
            "embed_ms": 0.0,
            "retrieve_ms": 0.0,
            "llm_ms": 0.0,
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "rerank_ms": 0.0,
            "bm25_build_ms": 0.0,
        }

    retrieval_info = retrieval_metrics(chunks, expected_docs, expected_keywords)
    retrieval_info["standard_filter"] = standard_filter
    retrieval_info["standard_filters"] = (
        list(getattr(retrieval, "standard_filters", []) or [])
        if retrieval is not None
        else standard_filters_all
    )
    if not retrieval_info["standard_filters"]:
        retrieval_info["standard_filters"] = standard_filters_all
    retrieval_info["vector_top1"] = (
        round(float(retrieval.vector_top1), 4)
        if retrieval is not None and getattr(retrieval, "vector_top1", None) is not None
        else None
    )
    retrieval_info["rerank_top1"] = (
        round(float(retrieval.rerank_top1), 4)
        if retrieval is not None and getattr(retrieval, "rerank_top1", None) is not None
        else None
    )
    retrieval_info["rerank_applied"] = bool(
        getattr(retrieval, "rerank_applied", False) if retrieval is not None else False
    )
    rerank_error = (
        getattr(retrieval, "rerank_error", None)
        if retrieval is not None
        else None
    )
    retrieval_info["rerank_error"] = str(rerank_error) if rerank_error else ""
    retrieval_info["rerank_fallback"] = (
        bool(getattr(retrieval, "rerank_fallback", False))
        if retrieval is not None
        else bool(result.rerank_fallback if result is not None else False)
    )
    if retrieval is None and result is not None:
        retrieval_info["rerank_error"] = result.rerank_error or ""
    retrieval_info["paired_standards"] = (
        list(getattr(retrieval, "paired_standards", []) or [])
        if retrieval is not None else []
    )
    retrieval_info["docs"] = [
        {
            "rank": rank,
            "doc_name": chunk.doc_name,
            "heading_path": chunk.heading_path,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "similarity": round(chunk.similarity, 4),
            "vector_score": (
                round(chunk.vector_score, 4)
                if chunk.vector_score is not None else None
            ),
            "bm25_rank": chunk.bm25_rank,
            "rrf_score": (
                round(chunk.rrf_score, 6)
                if chunk.rrf_score is not None else None
            ),
            "rerank_score": (
                round(chunk.rerank_score, 4)
                if chunk.rerank_score is not None else None
            ),
            "chunk_type": chunk.chunk_type,
            "preview": preview(chunk.text),
        }
        for rank, chunk in enumerate(chunks, 1)
    ]

    gate_info = {
        "grounded": bool(gate.grounded) if gate is not None else False,
        "stage": gate.stage if gate is not None else "REJECT_VECTOR",
        "top_similarity": (
            round(gate.top_similarity, 4) if gate is not None else 0.0
        ),
        "threshold": (
            round(gate.threshold, 4) if gate is not None else threshold
        ),
        "vector_top1": (
            round(gate.vector_top1, 4)
            if gate is not None and gate.vector_top1 is not None
            else None
        ),
        "rerank_top1": (
            round(gate.rerank_top1, 4)
            if gate is not None and gate.rerank_top1 is not None
            else None
        ),
        "rerank_threshold": (
            round(gate.rerank_threshold, 4)
            if gate is not None and gate.rerank_threshold is not None
            else None
        ),
        "rerank_applied": bool(gate.rerank_applied) if gate is not None else False,
        "reason": gate.reason if gate is not None else "未执行检索/门控",
    }

    answer_text = ""
    if result is not None:
        answer_text = result.answer
    answer_refused, refusal_evidence = detect_refusal(answer_text)
    gate_refused = not gate_info["grounded"]
    e2e_refused = gate_refused or answer_refused
    refusal_info = {
        "gate_refused": gate_refused,
        "answer_refused": answer_refused,
        "refusal_evidence": refusal_evidence,
        "e2e_refused": e2e_refused,
    }

    return {
        "id": sample["id"],
        "category": sample["category"],
        "question": question,
        "should_refuse": bool(sample.get("should_refuse")),
        "expected_docs": expected_docs,
        "expected_evidence_keywords": expected_keywords,
        "reference_answer": sample.get("reference_answer", ""),
        "source_hint": sample.get("source_hint", ""),
        "retrieval": retrieval_info,
        "gate": gate_info,
        "generation": generation,
        "refusal": refusal_info,
        "diagnosis": {
            "llm_declared_missing": bool(
                answer_refused
                and not sample.get("should_refuse")
                and generation is not None
                and generation.get("called")
                and generation.get("answer_keyword_coverage") is not None
                and generation["answer_keyword_coverage"] < 1.0
            ),
        },
        "timings": timings,
        "error": error,
    }


def compute_metrics(records: list[dict[str, Any]], retrieval_only: bool) -> dict[str, Any]:
    in_domain = [r for r in records if not r["should_refuse"]]
    ood = [r for r in records if r["should_refuse"]]

    hit_count = sum(1 for r in in_domain if r["retrieval"]["doc_hit"] is True)
    full_count = sum(
        1 for r in in_domain if r["retrieval"]["full_doc_recall"] is True
    )
    mrr_values = [
        r["retrieval"]["mrr"] if r["retrieval"]["mrr"] is not None else 0.0
        for r in in_domain
    ]
    evidence_values = [
        r["retrieval"]["evidence_keyword_recall"]
        if r["retrieval"]["evidence_keyword_recall"] is not None else 0.0
        for r in in_domain
    ]

    gate_pass_count = sum(1 for r in in_domain if r["gate"]["grounded"])
    ood_gate_count = sum(1 for r in ood if r["gate"]["grounded"] is False)
    ood_e2e_values = [
        bool(r["refusal"]["e2e_refused"]) for r in ood
    ] if not retrieval_only else []
    gate_stage_counts = Counter(str(r["gate"]["stage"]) for r in records)
    rerank_calls = sum(1 for r in records if r["gate"]["rerank_applied"])

    generated = [
        r for r in in_domain
        if r["generation"] is not None and r["generation"]["called"]
    ]
    answer_cov_values = [
        r["generation"]["answer_keyword_coverage"]
        for r in generated
        if r["generation"]["answer_keyword_coverage"] is not None
    ]
    citation_count = sum(
        1 for r in generated if r["generation"]["citation"]
    )

    retrieval_records = [r for r in records if r["retrieval"]["top1_similarity"]]
    in_domain_top1 = [r["retrieval"]["top1_similarity"] for r in in_domain]
    ood_top1 = [r["retrieval"]["top1_similarity"] for r in ood]
    in_domain_vector = [
        r["gate"]["vector_top1"] for r in in_domain
        if r["gate"].get("vector_top1") is not None
    ]
    ood_vector = [
        r["gate"]["vector_top1"] for r in ood
        if r["gate"].get("vector_top1") is not None
    ]
    in_domain_rerank = [
        r["gate"]["rerank_top1"] for r in in_domain
        if r["gate"].get("rerank_top1") is not None
    ]
    ood_rerank = [
        r["gate"]["rerank_top1"] for r in ood
        if r["gate"].get("rerank_top1") is not None
    ]
    llm_records = [
        r for r in records
        if r["generation"] is not None and r["generation"]["called"]
    ]

    total_cost = sum(
        r["generation"]["cost_cny"] for r in generated
        if r["generation"] is not None
    )

    return {
        "counts": {
            "total": len(records),
            "in_domain": len(in_domain),
            "ood": len(ood),
            "generated": len(generated),
        },
        "retrieval": {
            "doc_hit_rate": ratio(hit_count, len(in_domain)),
            "doc_hit_count": hit_count,
            "full_doc_recall_rate": ratio(full_count, len(in_domain)),
            "full_doc_recall_count": full_count,
            "mrr": mean(mrr_values),
            "evidence_keyword_recall": mean(evidence_values),
        },
        "gate": {
            "in_domain_pass_rate": ratio(gate_pass_count, len(in_domain)),
            "in_domain_pass_count": gate_pass_count,
            "ood_gate_refusal_rate": ratio(ood_gate_count, len(ood)),
            "ood_gate_refusal_count": ood_gate_count,
            "ood_e2e_refusal_rate": (
                None if retrieval_only else ratio(
                    sum(1 for value in ood_e2e_values if value), len(ood)
                )
            ),
            "ood_e2e_refusal_count": (
                None if retrieval_only else sum(1 for value in ood_e2e_values if value)
            ),
            "stage_counts": dict(gate_stage_counts),
            "rerank_calls": rerank_calls,
            "rerank_fallbacks": sum(
                1 for r in records if r["retrieval"].get("rerank_fallback")
            ),
        },
        "generation": {
            "answer_keyword_coverage": mean(answer_cov_values),
            "answer_evaluated_count": len(answer_cov_values),
            "citation_rate": ratio(citation_count, len(generated)),
            "citation_count": citation_count,
            "generation_evaluated_count": len(generated),
        },
        "timings": {
            "avg_embed_ms": mean([
                r["timings"]["embed_ms"] for r in records if r["timings"]
            ]),
            "avg_retrieve_ms": mean([
                r["timings"]["retrieve_ms"] for r in records if r["timings"]
            ]),
            "avg_rerank_ms": mean([
                r["timings"].get("rerank_ms", 0.0)
                for r in records if r["timings"]
            ]),
            "avg_bm25_build_ms": mean([
                r["timings"].get("bm25_build_ms", 0.0)
                for r in records if r["timings"]
            ]),
            "avg_llm_ms": mean([
                r["timings"]["llm_ms"] for r in llm_records
            ]),
            "avg_total_ms": mean([
                r["timings"]["total_ms"] for r in records if r["timings"]
            ]),
            "llm_call_count": len(llm_records),
        },
        "top1_distribution": {
            "in_domain": {
                "n": len(in_domain_top1),
                "min": min(in_domain_top1) if in_domain_top1 else None,
                "mean": mean(in_domain_top1),
                "max": max(in_domain_top1) if in_domain_top1 else None,
            },
            "ood": {
                "n": len(ood_top1),
                "min": min(ood_top1) if ood_top1 else None,
                "mean": mean(ood_top1),
                "max": max(ood_top1) if ood_top1 else None,
            },
        },
        "score_distributions": {
            "vector": {
                "in_domain": {
                    "n": len(in_domain_vector),
                    "min": min(in_domain_vector) if in_domain_vector else None,
                    "mean": mean(in_domain_vector),
                    "max": max(in_domain_vector) if in_domain_vector else None,
                },
                "ood": {
                    "n": len(ood_vector),
                    "min": min(ood_vector) if ood_vector else None,
                    "mean": mean(ood_vector),
                    "max": max(ood_vector) if ood_vector else None,
                },
            },
            "rerank": {
                "in_domain": {
                    "n": len(in_domain_rerank),
                    "min": min(in_domain_rerank) if in_domain_rerank else None,
                    "mean": mean(in_domain_rerank),
                    "max": max(in_domain_rerank) if in_domain_rerank else None,
                },
                "ood": {
                    "n": len(ood_rerank),
                    "min": min(ood_rerank) if ood_rerank else None,
                    "mean": mean(ood_rerank),
                    "max": max(ood_rerank) if ood_rerank else None,
                },
            },
        },
        "cost_cny": round(total_cost, 6),
        "retrieval_record_count": len(retrieval_records),
    }


def bad_case_reasons(record: dict[str, Any], retrieval_only: bool) -> list[str]:
    reasons: list[str] = []
    if record["error"]:
        reasons.append(f"执行错误：{record['error']}")

    if record["should_refuse"]:
        if not record["refusal"]["gate_refused"]:
            reasons.append("OOD 未被门控拦截（进入 LLM 调用）")
        if not retrieval_only and not record["refusal"]["e2e_refused"]:
            reasons.append("OOD LLM 回答未明确声明资料缺失/无法回答")
        return reasons

    if record["refusal"]["gate_refused"]:
        reasons.append("库内题被门控误拒答")
    if (
        not retrieval_only
        and record.get("diagnosis", {}).get("llm_declared_missing")
    ):
        reasons.append("库内题 LLM 明确声明资料缺失（疑似检索/上下文不足）")

    retrieval = record["retrieval"]
    if retrieval["doc_hit"] is False:
        reasons.append("Top-K 未命中任何期望文档")
    elif retrieval["full_doc_recall"] is False:
        reasons.append("Top-K 未覆盖全部期望文档")
    if retrieval["mrr"] is not None and retrieval["mrr"] < 1.0:
        reasons.append(f"首个命中排位为第 {1 / retrieval['mrr']:.0f} 名" if retrieval["mrr"] else "未命中期望文档")
    if (
        retrieval["evidence_keyword_recall"] is not None
        and retrieval["evidence_keyword_recall"] < 1.0
    ):
        reasons.append("Top-K 片段未命中全部证据关键词")

    generation = record["generation"]
    if not retrieval_only and generation is not None and generation["called"]:
        if (
            generation["answer_keyword_coverage"] is not None
            and generation["answer_keyword_coverage"] < 1.0
        ):
            reasons.append("LLM 回答未覆盖全部证据关键词")
        if not generation["citation"]:
            reasons.append("LLM 回答未包含 [n] 来源引用")
    return reasons


def build_per_category(
    records: list[dict[str, Any]],
    retrieval_only: bool,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["category"]].append(record)
    return {
        category: compute_metrics(grouped[category], retrieval_only)
        for category in CATEGORIES
        if grouped.get(category)
    }


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_markdown(
    *,
    meta: dict[str, Any],
    metrics: dict[str, Any],
    per_category: dict[str, Any],
    records: list[dict[str, Any]],
    warnings: list[str],
) -> str:
    retrieval_only = meta["mode"] == "retrieval_only"
    lines: list[str] = []
    lines.append(f"# SteelRAG 阶段四评测报告：`{meta['tag']}`")
    lines.append("")
    lines.append(f"- collection：`{meta['collection']}`")
    lines.append(f"- 评测集：`{meta['eval_file']}`")
    lines.append(f"- 模式：`{meta['mode']}`")
    lines.append(f"- Top-K：{meta['top_k']}；门控阈值：{meta['threshold']:.2f}")
    lines.append(f"- 开始：{meta['started_at']}；结束：{meta['finished_at']}")
    lines.append(f"- 总墙钟耗时：{meta['duration_sec']:.1f} s；LLM 费用估算：¥{metrics['cost_cny']:.6f}")
    lines.append("")
    if warnings:
        lines.append("> 校验提示：")
        for warning in warnings:
            lines.append(f"> - {warning}")
        lines.append("")

    counts = metrics["counts"]
    lines.append("## 1. 总体指标")
    lines.append("")
    overall_rows = [
        [
            "Doc Hit@K",
            fmt_pct(metrics["retrieval"]["doc_hit_rate"],
                    metrics["retrieval"]["doc_hit_count"], counts["in_domain"]),
            "仅统计库内题；Top-K 至少命中 1 个期望文档",
        ],
        [
            "Full Doc Recall@K",
            fmt_pct(metrics["retrieval"]["full_doc_recall_rate"],
                    metrics["retrieval"]["full_doc_recall_count"], counts["in_domain"]),
            "Top-K 同时覆盖全部期望文档",
        ],
        [
            "MRR@K",
            fmt_float(metrics["retrieval"]["mrr"], 4),
            "首个命中期望文档的倒数排名平均",
        ],
        [
            "Evidence Keyword Recall@K",
            fmt_pct(metrics["retrieval"]["evidence_keyword_recall"]),
            "Top-K 片段文本对证据关键词的平均命中率",
        ],
        [
            "In-Domain Pass Rate",
            fmt_pct(metrics["gate"]["in_domain_pass_rate"],
                    metrics["gate"]["in_domain_pass_count"], counts["in_domain"]),
            "库内题未被门控误拒答的比例",
        ],
        [
            "OOD Gate Refusal Rate",
            fmt_pct(metrics["gate"]["ood_gate_refusal_rate"],
                    metrics["gate"]["ood_gate_refusal_count"], counts["ood"]),
            "库外题直接被门控拦截、不调用 LLM 的比例",
        ],
        [
            "OOD End-to-End Refusal Rate",
            "—（retrieval-only 不测）" if retrieval_only else fmt_pct(
                metrics["gate"]["ood_e2e_refusal_rate"],
                metrics["gate"]["ood_e2e_refusal_count"], counts["ood"]
            ),
            "门控拒答或 LLM 明确声明资料缺失/无法回答",
        ],
        [
            "Answer Keyword Coverage",
            "—（retrieval-only 不测）" if retrieval_only else fmt_pct(
                metrics["generation"]["answer_keyword_coverage"]
            ),
            f"仅统计实际生成回答的库内题（n={metrics['generation']['answer_evaluated_count']}）",
        ],
        [
            "Citation Rate",
            "—（retrieval-only 不测）" if retrieval_only else fmt_pct(
                metrics["generation"]["citation_rate"],
                metrics["generation"]["citation_count"],
                metrics["generation"]["generation_evaluated_count"],
            ),
            "回答包含 [n] 来源引用的比例",
        ],
        [
            "平均检索耗时",
            f"embed {fmt_ms(metrics['timings']['avg_embed_ms'])} / "
            f"retrieve {fmt_ms(metrics['timings']['avg_retrieve_ms'])}",
            f"{counts['total']} 题平均",
        ],
        [
            "平均生成耗时",
            "—" if retrieval_only else fmt_ms(metrics["timings"]["avg_llm_ms"]),
            f"仅统计实际调用 LLM 的题（n={metrics['timings']['llm_call_count']}）",
        ],
        [
            "平均总耗时",
            fmt_ms(metrics["timings"]["avg_total_ms"]),
            f"{counts['total']} 题平均",
        ],
    ]
    lines.append(md_table(["指标", "数值", "口径"], overall_rows))
    lines.append("")

    lines.append("## 2. 分题型指标")
    lines.append("")
    category_rows: list[list[str]] = []
    for category, item in per_category.items():
        category_rows.append([
            category,
            f"{item['counts']['in_domain']}/{item['counts']['ood']}",
            fmt_pct(item["retrieval"]["doc_hit_rate"], None, None)
            if item["counts"]["in_domain"] else "—",
            fmt_pct(item["retrieval"]["full_doc_recall_rate"])
            if item["counts"]["in_domain"] else "—",
            fmt_float(item["retrieval"]["mrr"]) if item["counts"]["in_domain"] else "—",
            fmt_pct(item["retrieval"]["evidence_keyword_recall"])
            if item["counts"]["in_domain"] else "—",
            fmt_pct(item["gate"]["in_domain_pass_rate"])
            if item["counts"]["in_domain"] else "—",
            fmt_pct(item["gate"]["ood_gate_refusal_rate"])
            if item["counts"]["ood"] else "—",
            "—" if retrieval_only or not item["counts"]["ood"] else fmt_pct(
                item["gate"]["ood_e2e_refusal_rate"]
            ),
            "—" if retrieval_only or not item["counts"]["in_domain"] else fmt_pct(
                item["generation"]["answer_keyword_coverage"]
            ),
            "—" if retrieval_only or not item["generation"]["generation_evaluated_count"]
            else fmt_pct(item["generation"]["citation_rate"]),
            fmt_ms(item["timings"]["avg_total_ms"]),
        ])
    lines.append(md_table(
        ["题型", "库内/库外", "DocHit", "FullRecall", "MRR", "Evidence",
         "库内Pass", "OOD门控", "OOD端到端", "答案覆盖", "引用率", "平均耗时"],
        category_rows,
    ))
    lines.append("")

    lines.append("## 3. Top-1 相似度分布")
    lines.append("")
    lines.append(md_table(
        ["组别", "n", "min", "mean", "max"],
        [
            [
                "库内题",
                str(metrics["top1_distribution"]["in_domain"]["n"]),
                fmt_float(metrics["top1_distribution"]["in_domain"]["min"], 4),
                fmt_float(metrics["top1_distribution"]["in_domain"]["mean"], 4),
                fmt_float(metrics["top1_distribution"]["in_domain"]["max"], 4),
            ],
            [
                "库外题",
                str(metrics["top1_distribution"]["ood"]["n"]),
                fmt_float(metrics["top1_distribution"]["ood"]["min"], 4),
                fmt_float(metrics["top1_distribution"]["ood"]["mean"], 4),
                fmt_float(metrics["top1_distribution"]["ood"]["max"], 4),
            ],
        ],
    ))
    lines.append("")

    lines.append("## 3b. 双层门控与分数分布")
    lines.append("")
    stage_counts = metrics["gate"].get("stage_counts") or {}
    lines.append(md_table(
        ["门控阶段", "题数"],
        [[stage, str(count)] for stage, count in sorted(stage_counts.items())]
        or [["—", "0"]],
    ))
    lines.append("")
    lines.append(md_table(
        ["分数", "组别", "n", "min", "mean", "max"],
        [
            [
                "vector_score",
                "库内题",
                str(metrics["score_distributions"]["vector"]["in_domain"]["n"]),
                fmt_float(metrics["score_distributions"]["vector"]["in_domain"]["min"], 4),
                fmt_float(metrics["score_distributions"]["vector"]["in_domain"]["mean"], 4),
                fmt_float(metrics["score_distributions"]["vector"]["in_domain"]["max"], 4),
            ],
            [
                "vector_score",
                "库外题",
                str(metrics["score_distributions"]["vector"]["ood"]["n"]),
                fmt_float(metrics["score_distributions"]["vector"]["ood"]["min"], 4),
                fmt_float(metrics["score_distributions"]["vector"]["ood"]["mean"], 4),
                fmt_float(metrics["score_distributions"]["vector"]["ood"]["max"], 4),
            ],
            [
                "rerank_score",
                "库内题",
                str(metrics["score_distributions"]["rerank"]["in_domain"]["n"]),
                fmt_float(metrics["score_distributions"]["rerank"]["in_domain"]["min"], 4),
                fmt_float(metrics["score_distributions"]["rerank"]["in_domain"]["mean"], 4),
                fmt_float(metrics["score_distributions"]["rerank"]["in_domain"]["max"], 4),
            ],
            [
                "rerank_score",
                "库外题",
                str(metrics["score_distributions"]["rerank"]["ood"]["n"]),
                fmt_float(metrics["score_distributions"]["rerank"]["ood"]["min"], 4),
                fmt_float(metrics["score_distributions"]["rerank"]["ood"]["mean"], 4),
                fmt_float(metrics["score_distributions"]["rerank"]["ood"]["max"], 4),
            ],
        ],
    ))
    lines.append("")

    bad_cases = [
        record for record in records
        if bad_case_reasons(record, retrieval_only)
    ]
    lines.append(f"## 4. Bad Case 逐题诊断（{len(bad_cases)} 题未满分）")
    lines.append("")
    if not bad_cases:
        lines.append("全部题目满分。")
        lines.append("")
    for record in bad_cases:
        reasons = bad_case_reasons(record, retrieval_only)
        lines.append(f"### {record['id']} · {record['category']}")
        lines.append("")
        lines.append(f"- 问题：{record['question']}")
        lines.append(f"- 未满分原因：{'；'.join(reasons)}")
        lines.append(
            "- 期望文档：" + ("、".join(record["expected_docs"])
                              if record["expected_docs"] else "（库外题，无期望文档）")
        )
        lines.append(f"- 标准号过滤：`{record['retrieval'].get('standard_filters') or record['retrieval']['standard_filter'] or '无'}`")
        lines.append(
            f"- 门控：{record['gate']['stage']}；"
            f"vector={record['gate'].get('vector_top1')}；"
            f"rerank={record['gate'].get('rerank_top1')}；"
            f"Tier-1={record['gate']['threshold']:.2f}；"
            f"Tier-2={record['gate'].get('rerank_threshold')}"
        )
        if record.get("diagnosis", {}).get("llm_declared_missing"):
            lines.append("- LLM 缺失声明：是（回答中出现“未提供/无法回答”等表述）")
        if record["retrieval"]["docs"]:
            lines.append("- 实际 Top-K：")
            for doc in record["retrieval"]["docs"]:
                lines.append(
                    f"  {doc['rank']}. `{doc['doc_name']}` "
                    f"L{doc['start_line']}-{doc['end_line']} "
                    f"vector={doc.get('vector_score')} "
                    f"bm25={doc.get('bm25_rank')} "
                    f"rrf={doc.get('rrf_score')} "
                    f"rerank={doc.get('rerank_score')} "
                    f"type={doc['chunk_type']}"
                )
        else:
            lines.append("- 实际 Top-K：无召回结果")
        if record["retrieval"]["missing_docs"]:
            lines.append(
                "- 缺失文档：" + "、".join(record["retrieval"]["missing_docs"])
            )
        if record["retrieval"]["missing_keywords"]:
            lines.append(
                "- Top-K 缺失证据词：" + "、".join(record["retrieval"]["missing_keywords"])
            )
        generation = record["generation"]
        if generation is not None and generation.get("answer"):
            answer = generation["answer"].replace("\n", " ")
            lines.append(f"- 回答摘录：{answer[:400]}{'…' if len(answer) > 400 else ''}")
        if record["error"]:
            lines.append(f"- 错误：{record['error']}")
        lines.append("")

    lines.append("## 5. 指标口径与复现")
    lines.append("")
    lines.append("- 检索指标分母固定为全部库内题（19 题）；单题检索异常按未命中计 0。")
    lines.append("- `Full Doc Recall@K` 要求 Top-K 同时出现全部 `expected_docs`，用于暴露跨版本/多文档漏召回。")
    lines.append("- 证据关键词与回答关键词匹配前会做 NFKC 全角转半角、连接符统一和去空白，避免 `～`/`~`、`＋`/`+` 造成假阴性。")
    lines.append("- 证据关键词召回是词面覆盖指标：数字型关键词可能被同文档其他牌号/表格命中，出现“检索指标满分但 LLM 仍声明缺失”的情况（如 Q01）；此类题以 Bad Case 中的 LLM 缺失声明与人工复核为准。")
    lines.append("- OOD 端到端拒答：门控拒答，或 LLM 回答中出现“未提供/无法回答/资料不足”等明确声明。")
    lines.append("- 生成指标仅统计实际调用 LLM 的库内题；门控误拒答由 In-Domain Pass Rate 单独统计。")
    lines.append("- V2 检索链路：多标准号分路向量召回 + 纯 Python BM25 + RRF + Reranker；V1 复现加 `--v1`。")
    lines.append("- 本脚本不修改评测集与 Chroma collection；检索/门控/生成均复用 `steelrag.rag` 现有实现。")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="SteelRAG 阶段四：纯 Python 检索/门控/生成评测")
    parser.add_argument(
        "--eval-file", default="data/eval/steel_eval.json",
        help="评测集 JSON 路径（默认 data/eval/steel_eval.json）",
    )
    parser.add_argument(
        "--collection", default="steel_batch02",
        help="Chroma collection 名称（默认 steel_batch02）",
    )
    parser.add_argument(
        "--top-k", type=int, default=config.TOP_K,
        help=f"召回数量（默认 {config.TOP_K}）",
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help=(
            "Tier-1 向量阈值；默认 V2 "
            f"{config.SIMILARITY_THRESHOLD:.2f} / V1 "
            f"{config.V1_SIMILARITY_THRESHOLD:.2f}"
        ),
    )
    parser.add_argument(
        "--rerank-threshold", type=float, default=config.RERANK_THRESHOLD,
        help=f"Tier-2 精排阈值（默认 {config.RERANK_THRESHOLD:.2f}）",
    )
    parser.add_argument(
        "--tag", default="v2_optimized",
        help="输出文件标签（默认 v2_optimized）",
    )
    parser.add_argument(
        "--v1", action="store_true",
        help="回退 V1：单标准号过滤 + 纯向量检索（用于对照复现）",
    )
    parser.add_argument(
        "--no-rerank", action="store_true",
        help="关闭 Reranker，仅使用 BM25+向量 RRF 融合",
    )
    parser.add_argument(
        "--no-diversity", action="store_true",
        help="关闭跨文档防霸榜规则",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="只测检索与门控，不调用 DeepSeek 生成",
    )
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error("--top-k 必须 >= 1")

    v2 = not args.v1
    threshold = (
        args.threshold
        if args.threshold is not None
        else (config.SIMILARITY_THRESHOLD if v2 else config.V1_SIMILARITY_THRESHOLD)
    )

    eval_path = Path(args.eval_file)
    if not eval_path.is_absolute():
        eval_path = PROJECT_ROOT / eval_path

    started_at = datetime.now()
    started = time.perf_counter()

    print("=" * 78)
    print("SteelRAG 阶段四：评测")
    print("=" * 78)
    print(f"评测集     : {eval_path}")
    print(f"collection : {args.collection}")
    print(f"检索模式   : {'V1（单标准号+纯向量）' if not v2 else 'V2（多标准号+BM25+RRF+精排）'}")
    print(f"模式       : {'RETRIEVAL-ONLY' if args.retrieval_only else '全链路（检索+门控+生成）'}")
    print(f"Top-K      : {args.top_k}")
    print(f"Tier-1阈值 : {threshold:.2f}")
    print(f"Tier-2阈值 : {args.rerank_threshold:.2f}")
    print(f"Reranker   : {'ON' if v2 and not args.no_rerank else 'OFF'}")
    print(f"防霸榜     : {'ON' if v2 and not args.no_diversity else 'OFF'}")
    print(f"标签       : {args.tag}")

    try:
        data, samples = load_eval(eval_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 读取评测集失败：{type(exc).__name__}: {exc}")
        return 1

    try:
        doc_names = collection_doc_names(args.collection)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] 读取 collection 失败：{type(exc).__name__}: {exc}")
        return 1

    try:
        warnings = validate_samples(samples, doc_names)
    except ValueError as exc:
        print(f"[FAIL] 评测集校验失败：{exc}")
        return 1

    print(f"[OK] 加载 {len(samples)} 题；collection 含 {len(doc_names)} 份文档")
    for warning in warnings:
        print(f"[WARN] {warning}")

    retriever = Retriever(
        collection_name=args.collection,
        enable_hybrid=v2,
        enable_rerank=v2 and not args.no_rerank,
        enable_diversity=v2 and not args.no_diversity,
    )
    engine = None
    if not args.retrieval_only:
        engine = RAGEngine(
            collection_name=args.collection,
            top_k=args.top_k,
            threshold=threshold,
            v2=v2,
            rerank=not args.no_rerank,
            diversity=not args.no_diversity,
            rerank_threshold=args.rerank_threshold,
        )

    records: list[dict[str, Any]] = []
    for index, sample in enumerate(samples, 1):
        record = evaluate_question(
            sample,
            retriever=retriever,
            engine=engine,
            top_k=args.top_k,
            threshold=threshold,
            rerank_threshold=args.rerank_threshold,
            retrieval_only=args.retrieval_only,
        )
        records.append(record)
        status = "ERROR" if record["error"] else (
            "REFUSED" if record["refusal"]["gate_refused"] else "GROUNDED"
        )
        extra = ""
        if record["generation"] is not None and record["generation"]["called"]:
            coverage = record["generation"]["answer_keyword_coverage"]
            extra = (
                f" ans_cov={coverage:.2f}" if coverage is not None else ""
            ) + f" cite={'Y' if record['generation']['citation'] else 'N'}"
        print(
            f"[{index:>2}/{len(samples)}] {record['id']} {record['category']:<18} "
            f"{status:<8} {record['gate']['stage']:<14} "
            f"v={record['gate']['top_similarity']:.4f} "
            f"rr={record['gate']['rerank_top1']} "
            f"hit={record['retrieval']['doc_hit']} "
            f"full={record['retrieval']['full_doc_recall']} "
            f"mrr={record['retrieval']['mrr']} "
            f"ev={record['retrieval']['evidence_keyword_recall']} "
            f"{record['timings']['total_ms']:.0f}ms{extra}"
        )

    metrics = compute_metrics(records, args.retrieval_only)
    per_category = build_per_category(records, args.retrieval_only)
    finished_at = datetime.now()
    duration_sec = time.perf_counter() - started

    meta = {
        "tag": args.tag,
        "collection": args.collection,
        "eval_file": str(eval_path),
        "mode": "retrieval_only" if args.retrieval_only else "full",
        "retrieval_mode": "v2" if v2 else "v1",
        "rerank": bool(v2 and not args.no_rerank),
        "diversity": bool(v2 and not args.no_diversity),
        "rerank_threshold": args.rerank_threshold,
        "top_k": args.top_k,
        "threshold": threshold,
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": finished_at.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round(duration_sec, 2),
        "embed_model": config.EMBED_MODEL,
        "chat_model": "" if args.retrieval_only else config.CHAT_MODEL,
        "eval_version": data.get("version", ""),
        "batch": data.get("batch", ""),
    }

    report = {
        "meta": meta,
        "metrics": metrics,
        "per_category": per_category,
        "bad_cases": [
            {
                "id": record["id"],
                "category": record["category"],
                "question": record["question"],
                "reasons": bad_case_reasons(record, args.retrieval_only),
            }
            for record in records
            if bad_case_reasons(record, args.retrieval_only)
        ],
        "questions": records,
    }

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"eval_{args.tag}.json"
    md_path = reports_dir / f"eval_{args.tag}.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        build_markdown(
            meta=meta,
            metrics=metrics,
            per_category=per_category,
            records=records,
            warnings=warnings,
        ),
        encoding="utf-8",
    )

    print("")
    print("=" * 78)
    print("评测完成")
    print("=" * 78)
    print(f"库内题数          : {metrics['counts']['in_domain']}")
    print(f"库外题数          : {metrics['counts']['ood']}")
    print(f"Doc Hit@{args.top_k}          : "
          f"{fmt_pct(metrics['retrieval']['doc_hit_rate'], metrics['retrieval']['doc_hit_count'], metrics['counts']['in_domain'])}")
    print(f"Full Doc Recall@{args.top_k}  : "
          f"{fmt_pct(metrics['retrieval']['full_doc_recall_rate'], metrics['retrieval']['full_doc_recall_count'], metrics['counts']['in_domain'])}")
    print(f"MRR@{args.top_k}              : {fmt_float(metrics['retrieval']['mrr'], 4)}")
    print(f"Evidence Recall@{args.top_k}  : {fmt_pct(metrics['retrieval']['evidence_keyword_recall'])}")
    print(f"In-Domain Pass Rate: {fmt_pct(metrics['gate']['in_domain_pass_rate'])}")
    print(f"OOD Gate Refusal   : {fmt_pct(metrics['gate']['ood_gate_refusal_rate'])}")
    print(f"Gate Stages        : {metrics['gate']['stage_counts']}")
    if not args.retrieval_only:
        print(f"OOD E2E Refusal    : {fmt_pct(metrics['gate']['ood_e2e_refusal_rate'])}")
        print(f"Answer Coverage    : {fmt_pct(metrics['generation']['answer_keyword_coverage'])}")
        print(f"Citation Rate      : {fmt_pct(metrics['generation']['citation_rate'])}")
    print(f"总墙钟耗时        : {duration_sec:.1f} s")
    print(f"LLM 费用估算      : ¥{metrics['cost_cny']:.6f}")
    print(f"[INFO] JSON 报告: {json_path}")
    print(f"[INFO] MD 报告  : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
