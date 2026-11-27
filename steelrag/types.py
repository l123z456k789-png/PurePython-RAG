# -*- coding: utf-8 -*-
"""SteelRAG 共享数据类型。

这里只放跨阶段复用的纯数据结构，不依赖 chromadb / openai。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Scalar = str | int | float | bool
Metadata = dict[str, Scalar]


@dataclass(slots=True)
class Document:
    """一份已转换的 Markdown 文档。"""

    doc_name: str
    source_file: str
    text: str
    metadata: Metadata = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class Chunk:
    """切分后的检索单元。

    text   : 干净原文，写入 Chroma 的 documents 字段，用于展示与溯源。
    embed_text : 仅供 bge-m3 使用的带文档名/章节路径前缀文本。
    """

    chunk_id: str
    doc_name: str
    source_file: str
    text: str
    embed_text: str
    heading_path: str
    start_line: int
    end_line: int
    chunk_type: str
    split_strategy: str
    metadata: Metadata = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass(slots=True)
class RetrievedChunk:
    """一次检索返回的片段。"""

    chunk_id: str
    text: str
    metadata: Metadata
    distance: float
    similarity: float
    vector_score: float | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @property
    def doc_name(self) -> str:
        return str(self.metadata.get("doc_name", ""))

    @property
    def heading_path(self) -> str:
        value = self.metadata.get("heading_path", "")
        return str(value) if value else "（无标题）"

    @property
    def start_line(self) -> int:
        return int(self.metadata.get("start_line", 0) or 0)

    @property
    def end_line(self) -> int:
        return int(self.metadata.get("end_line", 0) or 0)

    @property
    def chunk_type(self) -> str:
        return str(self.metadata.get("chunk_type", "text"))


@dataclass(slots=True)
class GateDecision:
    grounded: bool
    top_similarity: float
    threshold: float
    reason: str
    stage: str = "PASS"
    vector_top1: float | None = None
    rerank_top1: float | None = None
    rerank_threshold: float | None = None
    rerank_applied: bool = False


@dataclass(slots=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0

    @property
    def cost_cny(self) -> float:
        from steelrag import config

        cached = min(self.cached_prompt_tokens, self.prompt_tokens)
        uncached = max(self.prompt_tokens - cached, 0)
        return (
            cached / 1_000_000 * config.DEEPSEEK_CACHED_INPUT_PRICE_CNY_PER_MTOK
            + uncached / 1_000_000 * config.DEEPSEEK_INPUT_PRICE_CNY_PER_MTOK
            + self.completion_tokens
            / 1_000_000
            * config.DEEPSEEK_OUTPUT_PRICE_CNY_PER_MTOK
        )


@dataclass(slots=True)
class Timings:
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(slots=True)
class Citation:
    index: int
    doc_name: str
    heading_path: str
    start_line: int
    end_line: int
    similarity: float
    chunk_type: str = "text"


@dataclass(slots=True)
class AnswerResult:
    question: str
    answer: str
    grounded: bool
    gate: GateDecision
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    timings: Timings
    usage: TokenUsage
    prompt_chars: int = 0
    model: str = ""
    error: str = ""
    rerank_fallback: bool = False
    rerank_error: str | None = None
    retrieval_only: bool = False

    @property
    def cost_cny(self) -> float:
        return self.usage.cost_cny


def sanitize_metadata(metadata: dict[str, Any]) -> Metadata:
    """把 metadata 收敛为 Chroma 支持的标量类型。

    ChromaDB 只接受 str/int/float/bool；None、list、dict 会直接报错。
    这里做统一清洗，避免脏值进入向量库。
    """

    clean: Metadata = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, bool):
            clean[str(key)] = value
        elif isinstance(value, (int, float)):
            clean[str(key)] = value
        elif isinstance(value, str):
            text = value.strip()
            if text:
                clean[str(key)] = text
        else:
            clean[str(key)] = str(value)
    return clean
