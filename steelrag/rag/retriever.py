# -*- coding: utf-8 -*-
"""Chroma 只读检索器（V1 / V2）。

V1：单标准号 metadata 过滤 + 向量 Top-K。
V2：多标准号分路召回 + 纯 Python BM25 + RRF 融合 + Reranker 精排 +
    跨文档防霸榜；所有 V1 行为仍可通过 enable_hybrid=False 复现。

余弦距离 -> 相似度：similarity = 1.0 - distance。
建库时必须使用 hnsw:space=cosine，否则这个换算不成立。
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import chromadb
from chromadb.config import Settings
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from steelrag import config
from steelrag.clients import get_siliconflow_client
from steelrag.rag.bm25 import BM25Index, canonical_standard
from steelrag.rag.reranker import Reranker
from steelrag.types import RetrievedChunk

_STANDARD_QUERY_RE = re.compile(
    r"(?P<prefix>Q\s*/\s*BQB|QBQB|GB\s*/\s*T|GBT|GB|AQ|YB\s*/\s*T|YBT|YB|ISO|ASTM|JIS)"
    r"\s*(?P<number>\d+(?:\.\d+)?)"
    r"\s*[-—–－−]\s*(?P<year>\d{4})",
    re.IGNORECASE,
)

_PREFIX_MAP = {"QBQB": "Q/BQB", "GBT": "GB/T", "YBT": "YB/T"}

_MULTI_DOC_CUES = ("两篇", "多篇", "分别", "对比", "比较", "差异", "变化", "版本")
_FRESHNESS_CUES = ("现行", "最新", "新版", "版本", "对比", "变化", "代替", "替代")

_TABLE_SEPARATOR_LINE_RE = re.compile(r"^[\s|:\-]+$")


def _is_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _is_markdown_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped or "-" not in stripped:
        return False
    return bool(_TABLE_SEPARATOR_LINE_RE.fullmatch(stripped)) and stripped.count("-") >= 3


def _table_header_prefix_bounds(lines: Sequence[str]) -> tuple[int, int]:
    """返回合并表格顶部“表题 + 表头 + 分隔行 + 表头续行”的起止行号。

    只识别 Markdown 管道表。表头续行最多保留 8 行，遇到含 ``±`` 的
    数据行即停止；这样即使超长截断，也不会丢掉列头。
    """

    first_pipe = next(
        (index for index, line in enumerate(lines) if _is_markdown_table_line(line)),
        None,
    )
    if first_pipe is None:
        return (0, 0)

    # 表题通常紧贴表格；最多向回保留 6 行，避免把正文大段带进来。
    start = max(0, first_pipe - 6)
    separator = next(
        (
            index
            for index in range(first_pipe + 1, min(first_pipe + 5, len(lines)))
            if _is_markdown_table_separator(lines[index])
        ),
        None,
    )
    if separator is None:
        return (start, first_pipe + 1)

    end = separator + 1
    continuation = 0
    while end < len(lines) and continuation < 8:
        line = lines[end]
        if not _is_markdown_table_line(line):
            break
        if "±" in line:
            break
        end += 1
        continuation += 1

    return (start, end)


def truncate_table_with_header(
    text: str,
    max_chars: int | None = None,
) -> str:
    """表头感知截断：保留完整表题/表头/分隔行，再在预算内保留主体首尾行。

    与直接 ``text[-max_chars:]`` 不同，本函数绝不把列头切掉；超长时在
    表格中部插入省略标记，同时保留开头数据行（主表）与结尾数据行（续块）。
    """

    budget = int(max_chars or config.MAX_CHUNK_CONTEXT_CHARS)
    if budget <= 0 or len(text) <= budget:
        return text

    lines = text.splitlines()
    prefix_start, prefix_end = _table_header_prefix_bounds(lines)
    if prefix_end <= prefix_start:
        # 不是 Markdown 管道表：退回旧行为，至少保留尾部内容。
        return text[-budget:]

    prefix = "\n".join(lines[prefix_start:prefix_end]).strip("\n")
    body = lines[prefix_end:]
    if not body:
        return prefix[:budget]

    marker_template = "\n…（表格中部省略 {omitted} 行）…\n"
    marker_reserve = len(marker_template.format(omitted=999999))
    body_budget = budget - len(prefix) - marker_reserve - 2
    if body_budget <= 0:
        return prefix[:budget]

    body_text = "\n".join(body)
    if len(body_text) <= body_budget:
        return (prefix + "\n" + body_text).strip()

    head_budget = int(body_budget * 0.6)
    tail_budget = body_budget - head_budget

    head_lines: list[str] = []
    head_used = 0
    for line in body:
        extra = len(line) + (1 if head_lines else 0)
        if head_used + extra > head_budget:
            break
        head_lines.append(line)
        head_used += extra

    tail_lines: list[str] = []
    tail_used = 0
    for line in reversed(body[len(head_lines) :]):
        extra = len(line) + (1 if tail_lines else 0)
        if tail_used + extra > tail_budget:
            break
        tail_lines.append(line)
        tail_used += extra
    tail_lines.reverse()

    if not head_lines and not tail_lines:
        return (prefix + "\n" + body_text[:body_budget]).strip()

    omitted = len(body) - len(head_lines) - len(tail_lines)
    if omitted <= 0:
        return (prefix + "\n" + "\n".join(head_lines + tail_lines)).strip()

    marker = marker_template.format(omitted=omitted)
    result = (
        prefix
        + "\n"
        + "\n".join(head_lines)
        + marker
        + "\n".join(tail_lines)
    ).strip()
    while len(result) > budget and tail_lines:
        tail_lines.pop(0)
        omitted += 1
        marker = marker_template.format(omitted=omitted)
        if tail_lines:
            result = (
                prefix
                + "\n"
                + "\n".join(head_lines)
                + marker
                + "\n".join(tail_lines)
            ).strip()
        else:
            result = (prefix + "\n" + "\n".join(head_lines)).strip()
    if len(result) > budget:
        result = result[:budget]
    return result


def is_multi_doc_query(question: str) -> bool:
    return any(cue in question for cue in _MULTI_DOC_CUES)


def wants_latest_standard(question: str) -> bool:
    return any(cue in question for cue in _FRESHNESS_CUES)


def _normalize_standard_match(match: re.Match[str]) -> str:
    prefix = re.sub(r"\s+", "", match.group("prefix")).upper()
    prefix = _PREFIX_MAP.get(prefix, prefix)
    return f"{prefix} {match.group('number')}-{match.group('year')}"


def extract_standard_filters(question: str) -> list[str]:
    """提取问题中出现的全部标准号，去重并保持出现顺序。"""

    results: list[str] = []
    seen: set[str] = set()
    for match in _STANDARD_QUERY_RE.finditer(question):
        standard = _normalize_standard_match(match)
        key = canonical_standard(standard)
        if key not in seen:
            seen.add(key)
            results.append(standard)
    return results


def extract_standard_filter(question: str) -> str:
    """兼容 V1：只返回第一个标准号。"""

    filters = extract_standard_filters(question)
    return filters[0] if filters else ""


class RetrievalError(RuntimeError):
    pass


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    embed_ms: float
    retrieve_ms: float
    standard_filter: str = ""
    standard_filters: list[str] = field(default_factory=list)
    vector_top1: float | None = None
    rerank_top1: float | None = None
    rerank_applied: bool = False
    rerank_fallback: bool = False
    rerank_error: str | None = None
    paired_standards: list[str] = field(default_factory=list)
    bm25_build_ms: float = 0.0
    vector_recall_ms: float = 0.0
    bm25_recall_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0


def _is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError),
    ):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and (status == 429 or status >= 500)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if left is None or right is None or len(left) == 0 or len(right) == 0:
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        af = float(a)
        bf = float(b)
        dot += af * bf
        left_norm += af * af
        right_norm += bf * bf
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


def rrf_fuse(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    rrf_k: int = config.RRF_K,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion，保留 vector/bm25 原始分数。"""

    merged: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, 1):
            chunk_id = chunk.chunk_id
            current = merged.get(chunk_id)
            if current is None:
                current = RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    distance=chunk.distance,
                    similarity=chunk.similarity,
                    vector_score=chunk.vector_score,
                    bm25_score=chunk.bm25_score,
                    bm25_rank=chunk.bm25_rank,
                    rrf_score=0.0,
                    rerank_score=chunk.rerank_score,
                )
                merged[chunk_id] = current
            else:
                if chunk.vector_score is not None:
                    current.vector_score = chunk.vector_score
                    current.similarity = chunk.vector_score
                    current.distance = 1.0 - chunk.vector_score
                if chunk.bm25_score is not None:
                    if current.bm25_score is None or chunk.bm25_score > current.bm25_score:
                        current.bm25_score = chunk.bm25_score
                    if current.bm25_rank is None or (
                        chunk.bm25_rank is not None and chunk.bm25_rank < current.bm25_rank
                    ):
                        current.bm25_rank = chunk.bm25_rank
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (
                rrf_k + rank
            )

    for chunk_id, score in rrf_scores.items():
        merged[chunk_id].rrf_score = score
    return sorted(
        merged.values(),
        key=lambda item: (-(item.rrf_score or 0.0), item.chunk_id),
    )


def select_balanced(
    candidates: list[RetrievedChunk],
    top_k: int,
    standards: list[str],
) -> list[RetrievedChunk]:
    """多标准号场景：先保证每个标准至少拿到均衡配额，再按分数补齐。"""

    if top_k <= 0:
        return []
    if not standards:
        return candidates[:top_k]

    quota = max(1, top_k // len(standards))
    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()

    for standard in standards:
        taken = 0
        for chunk in candidates:
            if taken >= quota:
                break
            if chunk.chunk_id in selected_ids:
                continue
            if str(chunk.metadata.get("standard_no", "")) == standard:
                selected.append(chunk)
                selected_ids.add(chunk.chunk_id)
                taken += 1

    for chunk in candidates:
        if len(selected) >= top_k:
            break
        if chunk.chunk_id not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)

    order = {chunk.chunk_id: index for index, chunk in enumerate(candidates)}
    selected.sort(key=lambda chunk: order.get(chunk.chunk_id, 10**9))
    return selected[:top_k]


def select_with_diversity(
    candidates: list[RetrievedChunk],
    top_k: int,
    *,
    max_per_doc: int = config.MAX_PER_DOC,
    min_rerank_score: float = config.DIVERSITY_MIN_RERANK,
) -> list[RetrievedChunk]:
    """跨文档防霸榜：单文档占满 max_per_doc 后，优先让高分异文档进入。"""

    if top_k <= 0:
        return []

    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()
    per_doc: Counter[str] = Counter()

    for chunk in candidates:
        if len(selected) >= top_k:
            break
        doc_name = chunk.doc_name
        if per_doc[doc_name] >= max_per_doc:
            has_alternative = any(
                other.chunk_id not in selected_ids
                and other.doc_name != doc_name
                and (other.rerank_score or 0.0) >= min_rerank_score
                for other in candidates
            )
            if has_alternative:
                continue
        selected.append(chunk)
        selected_ids.add(chunk.chunk_id)
        per_doc[doc_name] += 1

    for chunk in candidates:
        if len(selected) >= top_k:
            break
        if chunk.chunk_id not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)

    return selected[:top_k]


class Retriever:
    def __init__(
        self,
        collection_name: str | None = None,
        embed_client=None,
        chroma_dir=None,
        *,
        enable_hybrid: bool = False,
        enable_rerank: bool = False,
        enable_diversity: bool = False,
    ) -> None:
        self.collection_name = collection_name or config.COLLECTION_NAME
        # rag 只读链路不 import ingest.embedder；查询向量在这里用共享客户端生成。
        self.embed_client = embed_client
        self.chroma_dir = chroma_dir or config.CHROMA_DIR
        self.enable_hybrid = bool(enable_hybrid)
        self.enable_rerank = bool(enable_rerank)
        self.enable_diversity = bool(enable_diversity)
        self._client = None
        self._collection = None
        self._reranker: Reranker | None = None

    def _embed_query(self, question: str) -> list[float]:
        client = self.embed_client or get_siliconflow_client()
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = client.embeddings.create(
                    model=config.EMBED_MODEL,
                    input=[question],
                    encoding_format="float",
                )
                if not response.data:
                    raise RetrievalError("查询向量接口返回空 data")
                vector = response.data[0].embedding
                if isinstance(vector, str) or vector is None:
                    raise RetrievalError("查询向量格式异常（期望 float 列表）")
                values = [float(item) for item in vector]
                if len(values) != config.EMBED_DIM:
                    raise RetrievalError(
                        f"查询向量维度异常：期望 {config.EMBED_DIM}，实际 {len(values)}"
                    )
                return values
            except Exception as exc:
                last_error = exc
                if attempt >= 2 or not _is_retryable(exc):
                    raise RetrievalError(
                        f"查询向量化失败：{type(exc).__name__}: {exc}"
                    ) from exc
                time.sleep(1.0 * (2 ** attempt))
        raise RetrievalError(f"查询向量化失败：{last_error}")

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        if not self.chroma_dir.exists():
            raise RetrievalError(
                f"Chroma 目录不存在: {self.chroma_dir}。请先运行 python scripts/build_index.py"
            )
        self._client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        try:
            self._collection = self._client.get_collection(self.collection_name)
        except Exception as exc:
            raise RetrievalError(
                f"找不到 collection {self.collection_name!r}。"
                "请先运行 python scripts/build_index.py 完成建库。"
            ) from exc
        return self._collection

    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def _query_vector(
        self,
        collection,
        query_vector: list[float],
        n_results: int,
        *,
        standard_no: str | None = None,
        strict: bool = False,
    ) -> list[RetrievedChunk]:
        kwargs = {
            "query_embeddings": [query_vector],
            "n_results": max(1, int(n_results)),
            "include": ["documents", "metadatas", "distances"],
        }
        if standard_no:
            kwargs["where"] = {"standard_no": standard_no}
        try:
            result = collection.query(**kwargs)
        except Exception as exc:
            if strict:
                raise RetrievalError(
                    f"Chroma 查询失败: {type(exc).__name__}: {exc}"
                ) from exc
            return []

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        chunks: list[RetrievedChunk] = []
        for index, chunk_id in enumerate(ids):
            distance = float(distances[index]) if index < len(distances) else 1.0
            similarity = 1.0 - distance
            metadata = dict(metadatas[index] or {}) if index < len(metadatas) else {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(documents[index]) if index < len(documents) else "",
                    metadata=metadata,
                    distance=distance,
                    similarity=similarity,
                    vector_score=similarity,
                )
            )
        chunks.sort(key=lambda item: item.similarity, reverse=True)
        return chunks

    def _bm25_chunks(
        self,
        question: str,
        bm25: BM25Index,
        top_n: int,
        *,
        allowed_ids: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for rank, (chunk_id, score) in enumerate(
            bm25.search(question, top_n, allowed_ids=allowed_ids), 1
        ):
            text, metadata = bm25.record(chunk_id)
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=dict(metadata),
                    distance=1.0,
                    similarity=0.0,
                    vector_score=None,
                    bm25_score=score,
                    bm25_rank=rank,
                )
            )
        return chunks

    def _ensure_vector_scores(
        self,
        collection,
        query_vector: list[float],
        chunks: list[RetrievedChunk],
    ) -> None:
        """为 BM25-only 候选补齐向量余弦分，供门控与 debug 展示。"""

        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        try:
            data = collection.get(ids=ids, include=["embeddings"])
        except Exception:
            return
        embeddings = data.get("embeddings")
        if embeddings is None:
            return
        returned_ids = data.get("ids") or []
        embedding_by_id = {
            str(chunk_id): embedding
            for chunk_id, embedding in zip(returned_ids, embeddings)
        }
        for chunk in chunks:
            embedding = embedding_by_id.get(chunk.chunk_id)
            if embedding is None:
                continue
            score = _cosine(query_vector, embedding)
            chunk.vector_score = score
            chunk.similarity = score
            chunk.distance = 1.0 - score

    def _select_final(
        self,
        candidates: list[RetrievedChunk],
        top_k: int,
        standards: list[str],
        *,
        rerank_applied: bool,
        question: str,
    ) -> list[RetrievedChunk]:
        if len(standards) >= 2:
            selected = select_balanced(candidates, top_k, standards)
        elif (
            rerank_applied
            and self.enable_diversity
            and top_k >= 5
            and len(standards) != 1
        ):
            selected = select_with_diversity(
                candidates,
                top_k,
                max_per_doc=(
                    2 if is_multi_doc_query(question) else config.MAX_PER_DOC
                ),
            )
        else:
            selected = candidates[:top_k]

        if len(selected) < top_k:
            selected_ids = {chunk.chunk_id for chunk in selected}
            for chunk in candidates:
                if len(selected) >= top_k:
                    break
                if chunk.chunk_id not in selected_ids:
                    selected.append(chunk)
                    selected_ids.add(chunk.chunk_id)

        order = {chunk.chunk_id: index for index, chunk in enumerate(candidates)}
        selected.sort(key=lambda chunk: order.get(chunk.chunk_id, 10**9))
        return selected[:top_k]

    def _merge_table_siblings(
        self,
        bm25: BM25Index,
        chunks: list[RetrievedChunk],
        *,
        extra_bm25: BM25Index | None = None,
    ) -> list[RetrievedChunk]:
        """把同一行号范围的表格拆分续块合并回主块，修复表头/续行分离。"""

        merged_chunks: list[RetrievedChunk] = []
        seen_groups: set[tuple[str, int, int]] = set()
        for chunk in chunks:
            if chunk.chunk_type != "table":
                merged_chunks.append(chunk)
                continue
            group_key = (chunk.doc_name, chunk.start_line, chunk.end_line)
            if group_key in seen_groups:
                merged_chunks.append(chunk)
                continue
            seen_groups.add(group_key)
            siblings = bm25.siblings(chunk.chunk_id)
            if not siblings and extra_bm25 is not None:
                siblings = extra_bm25.siblings(chunk.chunk_id)
            if not siblings:
                merged_chunks.append(chunk)
                continue
            parts = [chunk.text.strip()]
            for _, sibling_text, _ in siblings:
                text = sibling_text.strip()
                if text and text not in parts:
                    parts.append(text)
            combined = "\n".join(parts)
            combined = truncate_table_with_header(
                combined, config.MAX_CHUNK_CONTEXT_CHARS
            )
            merged_chunks.append(
                RetrievedChunk(
                    chunk_id=f"{chunk.chunk_id}::merged",
                    text=combined,
                    metadata=dict(chunk.metadata),
                    distance=chunk.distance,
                    similarity=chunk.similarity,
                    vector_score=chunk.vector_score,
                    bm25_score=chunk.bm25_score,
                    bm25_rank=chunk.bm25_rank,
                    rrf_score=chunk.rrf_score,
                    rerank_score=chunk.rerank_score,
                )
            )
        return merged_chunks

    def _retrieve_v1(
        self,
        question: str,
        collection,
        query_vector: list[float],
        k: int,
        embed_ms: float,
        *,
        extra_index=None,
    ) -> RetrievalResult:
        standard_filter = extract_standard_filter(question)
        retrieve_started = time.perf_counter()
        if standard_filter:
            chunks = self._query_vector(
                collection, query_vector, k, standard_no=standard_filter
            )
            # 标准号过滤过严（例如元数据缺失）时回退全库。
            if not chunks:
                chunks = self._query_vector(collection, query_vector, k, strict=True)
        else:
            chunks = self._query_vector(collection, query_vector, k, strict=True)

        if extra_index is not None:
            temp_chunks = extra_index.vector_search(query_vector, k)
            existing_ids = {item.chunk_id for item in chunks}
            chunks.extend(
                item for item in temp_chunks if item.chunk_id not in existing_ids
            )
            chunks.sort(key=lambda item: item.similarity, reverse=True)
            chunks = chunks[:k]

        retrieve_ms = (time.perf_counter() - retrieve_started) * 1000
        vector_top1 = max((chunk.similarity for chunk in chunks), default=0.0)

        return RetrievalResult(
            chunks=chunks,
            embed_ms=embed_ms,
            retrieve_ms=retrieve_ms,
            standard_filter=standard_filter,
            standard_filters=[standard_filter] if standard_filter else [],
            vector_top1=vector_top1,
        )

    def _retrieve_v2(
        self,
        question: str,
        collection,
        query_vector: list[float],
        k: int,
        embed_ms: float,
        *,
        vector_threshold: float | None,
        extra_index=None,
    ) -> RetrievalResult:
        total_started = time.perf_counter()
        bm25 = BM25Index.get(self.collection_name, collection)

        extra_bm25 = None
        extra_vector_chunks: list[RetrievedChunk] = []
        extra_bm25_chunks: list[RetrievedChunk] = []
        if extra_index is not None:
            extra_bm25 = extra_index.bm25
            extra_vector_chunks = extra_index.vector_search(
                query_vector, config.VECTOR_RECALL_K
            )
            extra_bm25_chunks = extra_index.bm25_search(
                question, config.BM25_RECALL_K
            )
            extra_index.fill_vector_scores(query_vector, extra_bm25_chunks)

        raw_filters = extract_standard_filters(question)
        standards: list[str] = []
        for item in raw_filters:
            actual = bm25.resolve_standard(item)
            if actual not in standards:
                standards.append(actual)

        vector_lists: list[list[RetrievedChunk]] = []
        bm25_lists: list[list[RetrievedChunk]] = []

        vector_started = time.perf_counter()
        if len(standards) >= 2:
            for standard in standards:
                chunks = self._query_vector(
                    collection,
                    query_vector,
                    config.VECTOR_RECALL_K,
                    standard_no=standard,
                )
                if chunks:
                    vector_lists.append(chunks)
                allowed_ids = bm25.ids_for_standard(standard)
                if allowed_ids:
                    bm_chunks = self._bm25_chunks(
                        question,
                        bm25,
                        config.BM25_RECALL_K,
                        allowed_ids=allowed_ids,
                    )
                    if bm_chunks:
                        bm25_lists.append(bm_chunks)
            if not vector_lists and not bm25_lists:
                chunks = self._query_vector(
                    collection, query_vector, config.VECTOR_RECALL_K, strict=True
                )
                if chunks:
                    vector_lists.append(chunks)
                bm_chunks = self._bm25_chunks(
                    question, bm25, config.BM25_RECALL_K
                )
                if bm_chunks:
                    bm25_lists.append(bm_chunks)
        elif len(standards) == 1:
            standard = standards[0]
            chunks = self._query_vector(
                collection,
                query_vector,
                config.VECTOR_RECALL_K,
                standard_no=standard,
            )
            if not chunks:
                chunks = self._query_vector(
                    collection, query_vector, config.VECTOR_RECALL_K, strict=True
                )
            if chunks:
                vector_lists.append(chunks)

            allowed_ids = bm25.ids_for_standard(standard)
            bm_chunks = (
                self._bm25_chunks(
                    question,
                    bm25,
                    config.BM25_RECALL_K,
                    allowed_ids=allowed_ids,
                )
                if allowed_ids
                else []
            )
            if not bm_chunks:
                bm_chunks = self._bm25_chunks(
                    question, bm25, config.BM25_RECALL_K
                )
            if bm_chunks:
                bm25_lists.append(bm_chunks)
        else:
            chunks = self._query_vector(
                collection, query_vector, config.VECTOR_RECALL_K, strict=True
            )
            if chunks:
                vector_lists.append(chunks)
            bm_chunks = self._bm25_chunks(
                question, bm25, config.BM25_RECALL_K
            )
            if bm_chunks:
                bm25_lists.append(bm_chunks)

        if extra_vector_chunks:
            vector_lists.append(extra_vector_chunks)
        if extra_bm25_chunks:
            bm25_lists.append(extra_bm25_chunks)

        vector_recall_ms = (time.perf_counter() - vector_started) * 1000

        vector_top1 = max(
            (
                chunk.vector_score or 0.0
                for chunks in vector_lists
                for chunk in chunks
            ),
            default=0.0,
        )

        fusion_started = time.perf_counter()
        fused = rrf_fuse(vector_lists + bm25_lists)
        if len(standards) >= 2:
            fusion_candidates = select_balanced(
                fused, config.FUSION_TOP_N, standards
            )
        else:
            fusion_candidates = fused[: config.FUSION_TOP_N]
        self._ensure_vector_scores(collection, query_vector, fusion_candidates)
        if vector_top1 <= 0:
            vector_top1 = max(
                (chunk.vector_score or 0.0 for chunk in fusion_candidates),
                default=0.0,
            )

        # 同族标准版本配对：查询含“现行/最新/对比”等意图且已召回某标准时，
        # 把同族最新版候选补入精排池，避免旧版把新版挤出 Top-20。
        paired_standards: list[str] = []
        if wants_latest_standard(question) and fusion_candidates:
            present_standards = {
                str(chunk.metadata.get("standard_no", "")).strip()
                for chunk in fusion_candidates
                if str(chunk.metadata.get("standard_no", "")).strip()
            }
            extras: list[RetrievedChunk] = []
            seen_ids = {chunk.chunk_id for chunk in fusion_candidates}
            for standard_no in sorted(present_standards):
                latest = bm25.latest_in_family(standard_no)
                if (
                    not latest
                    or latest in present_standards
                    or latest in paired_standards
                ):
                    continue
                paired_standards.append(latest)
                allowed_ids = bm25.ids_for_standard(latest)
                if allowed_ids:
                    for chunk in self._bm25_chunks(
                        question,
                        bm25,
                        config.FUSION_TOP_N,
                        allowed_ids=allowed_ids,
                    ):
                        if chunk.chunk_id not in seen_ids:
                            extras.append(chunk)
                            seen_ids.add(chunk.chunk_id)
                for chunk in self._query_vector(
                    collection,
                    query_vector,
                    config.VECTOR_RECALL_K,
                    standard_no=latest,
                ):
                    if chunk.chunk_id not in seen_ids:
                        extras.append(chunk)
                        seen_ids.add(chunk.chunk_id)

            if extras:
                extras.sort(
                    key=lambda item: (
                        item.bm25_rank if item.bm25_rank is not None else 10**9,
                        -(item.vector_score or 0.0),
                    )
                )
                reserve = max(3, config.FUSION_TOP_N // 4)
                keep = fusion_candidates[
                    : max(0, config.FUSION_TOP_N - reserve)
                ]
                merged = list(keep)
                merged_ids = {chunk.chunk_id for chunk in merged}
                for chunk in extras:
                    if len(merged) >= config.FUSION_TOP_N:
                        break
                    if chunk.chunk_id not in merged_ids:
                        merged.append(chunk)
                        merged_ids.add(chunk.chunk_id)
                self._ensure_vector_scores(collection, query_vector, merged)
                for chunk in merged:
                    if chunk.rrf_score is None:
                        chunk.rrf_score = 1.0 / (
                            config.RRF_K + config.FUSION_TOP_N
                        )
                fusion_candidates = merged

        fusion_ms = (time.perf_counter() - fusion_started) * 1000

        rerank_applied = False
        rerank_fallback = False
        rerank_error: str | None = None
        rerank_top1: float | None = None
        rerank_ms = 0.0

        if vector_threshold is not None and vector_top1 < vector_threshold:
            # Tier-1 已判定低置信度：跳过 Reranker，直接按 RRF 截断返回。
            fusion_candidates.sort(
                key=lambda item: (-(item.rrf_score or 0.0), item.chunk_id)
            )
        elif self.enable_rerank and fusion_candidates:
            rerank_started = time.perf_counter()
            try:
                reranker = self._get_reranker()
                documents = [
                    (
                        f"{chunk.doc_name}\n{chunk.heading_path}\n{chunk.text}"
                    )[: config.MAX_CHUNK_CONTEXT_CHARS]
                    for chunk in fusion_candidates
                ]
                scores = reranker.rerank(question, documents)
                for chunk, score in zip(fusion_candidates, scores):
                    chunk.rerank_score = float(score)
                fusion_candidates.sort(
                    key=lambda item: (
                        -(item.rerank_score or 0.0),
                        -(item.rrf_score or 0.0),
                        item.chunk_id,
                    )
                )
                rerank_applied = True
                rerank_top1 = max(
                    (chunk.rerank_score or 0.0 for chunk in fusion_candidates),
                    default=0.0,
                )
            except Exception as exc:  # noqa: BLE001 - 精排失败自动回退 RRF
                rerank_error = f"{type(exc).__name__}: {exc}"
                rerank_fallback = True
                print(f"[WARN] Rerank 降级为 RRF：{rerank_error}")
                fusion_candidates.sort(
                    key=lambda item: (-(item.rrf_score or 0.0), item.chunk_id)
                )
            rerank_ms = (time.perf_counter() - rerank_started) * 1000
        else:
            fusion_candidates.sort(
                key=lambda item: (-(item.rrf_score or 0.0), item.chunk_id)
            )

        selected = self._select_final(
            fusion_candidates,
            k,
            standards,
            rerank_applied=rerank_applied,
            question=question,
        )
        selected = self._merge_table_siblings(
            bm25, selected, extra_bm25=extra_bm25
        )
        retrieve_ms = (time.perf_counter() - total_started) * 1000

        return RetrievalResult(
            chunks=selected,
            embed_ms=embed_ms,
            retrieve_ms=retrieve_ms,
            standard_filter=(
                standards[0]
                if len(standards) == 1
                else (", ".join(standards) if standards else "")
            ),
            standard_filters=standards,
            vector_top1=vector_top1,
            rerank_top1=rerank_top1,
            rerank_applied=rerank_applied,
            rerank_fallback=rerank_fallback,
            rerank_error=rerank_error,
            paired_standards=paired_standards,
            bm25_build_ms=bm25.build_ms,
            vector_recall_ms=vector_recall_ms,
            bm25_recall_ms=0.0,
            fusion_ms=fusion_ms,
            rerank_ms=rerank_ms,
        )

    def retrieve_with_options(
        self,
        question: str,
        top_k: int | None = None,
        *,
        vector_threshold: float | None = None,
        extra_index=None,
    ) -> RetrievalResult:
        question = question.strip()
        if not question:
            raise RetrievalError("问题不能为空。")

        k = max(1, int(top_k or config.TOP_K))
        collection = self._get_collection()

        embed_started = time.perf_counter()
        query_vector = self._embed_query(question)
        embed_ms = (time.perf_counter() - embed_started) * 1000

        if self.enable_hybrid:
            return self._retrieve_v2(
                question,
                collection,
                query_vector,
                k,
                embed_ms,
                vector_threshold=vector_threshold,
                extra_index=extra_index,
            )
        return self._retrieve_v1(
            question,
            collection,
            query_vector,
            k,
            embed_ms,
            extra_index=extra_index,
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        *,
        extra_index=None,
    ) -> RetrievalResult:
        return self.retrieve_with_options(
            question, top_k=top_k, extra_index=extra_index
        )
