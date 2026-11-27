# -*- coding: utf-8 -*-
"""会话级临时文档索引（内存，不写 Chroma/硬盘）。

网页端上传的 .md/.txt 用现有 splitter 切分、Embedder 向量化后放在这里；
检索时同时提供向量召回与 BM25 召回，供 Retriever 与库内结果做 RRF 融合。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from steelrag.rag.bm25 import BM25Index
from steelrag.types import Chunk, RetrievedChunk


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


class TemporaryIndex:
    """已切分并向量化的临时上传文档。"""

    def __init__(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"临时索引数量不一致：chunks={len(chunks)}，embeddings={len(embeddings)}"
            )
        if embeddings:
            dimensions = {len(vector) for vector in embeddings}
            if len(dimensions) > 1:
                raise ValueError(f"临时索引向量维度不一致：{sorted(dimensions)}")

        self.chunks = list(chunks)
        self.embeddings = [[float(value) for value in vector] for vector in embeddings]
        self._chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self._embedding_by_id = {
            chunk.chunk_id: vector
            for chunk, vector in zip(self.chunks, self.embeddings)
        }
        self.bm25 = BM25Index(
            ids=[chunk.chunk_id for chunk in self.chunks],
            texts=[chunk.text for chunk in self.chunks],
            metadatas=[dict(chunk.metadata) for chunk in self.chunks],
        )

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def doc_names(self) -> list[str]:
        names: list[str] = []
        for chunk in self.chunks:
            if chunk.doc_name not in names:
                names.append(chunk.doc_name)
        return names

    def vector_search(
        self,
        query_vector: list[float],
        top_n: int,
    ) -> list[RetrievedChunk]:
        if top_n <= 0 or not self.chunks:
            return []
        scored = [
            (_cosine(query_vector, vector), chunk)
            for chunk, vector in zip(self.chunks, self.embeddings)
        ]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        results: list[RetrievedChunk] = []
        for similarity, chunk in scored[:top_n]:
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    distance=1.0 - similarity,
                    similarity=similarity,
                    vector_score=similarity,
                )
            )
        return results

    def bm25_search(self, question: str, top_n: int) -> list[RetrievedChunk]:
        if top_n <= 0 or not self.chunks:
            return []
        results: list[RetrievedChunk] = []
        for rank, (chunk_id, score) in enumerate(
            self.bm25.search(question, top_n), 1
        ):
            chunk = self._chunk_by_id[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    distance=1.0,
                    similarity=0.0,
                    vector_score=None,
                    bm25_score=score,
                    bm25_rank=rank,
                )
            )
        return results

    def fill_vector_scores(
        self,
        query_vector: list[float],
        retrieved: list[RetrievedChunk],
    ) -> None:
        for chunk in retrieved:
            if chunk.vector_score is not None:
                continue
            embedding = self._embedding_by_id.get(chunk.chunk_id)
            if embedding is None:
                continue
            score = _cosine(query_vector, embedding)
            chunk.vector_score = score
            chunk.similarity = score
            chunk.distance = 1.0 - score

    def siblings(self, chunk_id: str) -> list[tuple[str, str, dict]]:
        return self.bm25.siblings(chunk_id)
