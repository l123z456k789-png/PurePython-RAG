# -*- coding: utf-8 -*-
"""临时上传文档索引与库内/库外联合检索测试。"""

from __future__ import annotations

import hashlib
import math
import unittest
from unittest.mock import patch

from steelrag import config
from steelrag.rag.bm25 import BM25Index
from steelrag.rag.retriever import Retriever
from steelrag.rag.temp_index import TemporaryIndex
from steelrag.types import Chunk


def _temp_chunk(
    name: str,
    text: str,
    *,
    start_line: int = 1,
    end_line: int = 2,
    chunk_type: str = "text",
    tag: str = "",
) -> Chunk:
    doc_name = f"[临时上传] {name}"
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    metadata = {
        "doc_name": doc_name,
        "source_file": name,
        "heading_path": "临时资料",
        "chunk_type": chunk_type,
        "split_strategy": "temp",
        "start_line": start_line,
        "end_line": end_line,
        "is_temp": True,
    }
    return Chunk(
        chunk_id=f"temp::{name}::{digest}::{tag or start_line}",
        doc_name=doc_name,
        source_file=name,
        text=text,
        embed_text=f"[{doc_name}]\n{text}",
        heading_path="临时资料",
        start_line=start_line,
        end_line=end_line,
        chunk_type=chunk_type,
        split_strategy="temp",
        metadata=metadata,
    )


class TemporaryIndexTests(unittest.TestCase):
    def test_vector_and_bm25_search(self):
        chunks = [
            _temp_chunk("钛合金.txt", "TC4 钛合金叶片热等静压工艺参数"),
            _temp_chunk("钢板.md", "冷轧钢板厚度允许偏差与力学性能"),
        ]
        index = TemporaryIndex(
            chunks,
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        )

        vectors = index.vector_search([1.0, 0.0, 0.0, 0.0], top_n=2)
        self.assertEqual(vectors[0].doc_name, "[临时上传] 钛合金.txt")
        self.assertEqual(vectors[0].vector_score, 1.0)

        bm25_chunks = index.bm25_search("TC4 热等静压", top_n=2)
        self.assertEqual(bm25_chunks[0].doc_name, "[临时上传] 钛合金.txt")
        self.assertIsNone(bm25_chunks[0].vector_score)

        index.fill_vector_scores([1.0, 0.0, 0.0, 0.0], bm25_chunks)
        self.assertIsNotNone(bm25_chunks[0].vector_score)
        self.assertAlmostEqual(bm25_chunks[0].vector_score, 1.0, places=6)

    def test_rejects_mismatched_embedding_count(self):
        with self.assertRaises(ValueError):
            TemporaryIndex([_temp_chunk("a.txt", "a")], [])


def _cosine(left, right) -> float:
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) ** 2 for a in left))
    right_norm = math.sqrt(sum(float(b) ** 2 for b in right))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)


class _FakeVectorCollection:
    """最小 Chroma 只读替身：count/get/query，避免 Windows 文件锁。"""

    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def count(self) -> int:
        return len(self.records)

    def get(self, ids=None, include=None, where=None):
        include = list(include or [])
        records = self.records
        if ids is not None:
            id_set = set(ids)
            records = [item for item in records if item["id"] in id_set]
        if where:
            records = [
                item
                for item in records
                if all(item["metadata"].get(key) == value for key, value in where.items())
            ]
        result = {"ids": [item["id"] for item in records]}
        if "documents" in include or not include:
            result["documents"] = [item["text"] for item in records]
        if "metadatas" in include or not include:
            result["metadatas"] = [item["metadata"] for item in records]
        if "embeddings" in include:
            result["embeddings"] = [item["embedding"] for item in records]
        return result

    def query(self, query_embeddings, n_results, include=None, where=None):
        query = query_embeddings[0]
        records = self.records
        if where:
            records = [
                item
                for item in records
                if all(item["metadata"].get(key) == value for key, value in where.items())
            ]
        scored = sorted(
            (
                (1.0 - _cosine(query, item["embedding"]), item)
                for item in records
            ),
            key=lambda pair: pair[0],
        )
        top = scored[: max(1, int(n_results))]
        return {
            "ids": [[item["id"] for _, item in top]],
            "documents": [[item["text"] for _, item in top]],
            "metadatas": [[item["metadata"] for _, item in top]],
            "distances": [[distance for distance, _ in top]],
        }


class JointRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.collection = _FakeVectorCollection(
            [
                {
                    "id": "perm-1",
                    "text": "冷轧钢板厚度允许偏差 表2 ±0.09",
                    "embedding": [1.0, 0.0, 0.0, 0.0],
                    "metadata": {
                        "doc_name": "库内钢板标准",
                        "heading_path": "表2",
                        "start_line": 1,
                        "end_line": 2,
                        "chunk_type": "text",
                        "standard_no": "GB/T 708-2026",
                    },
                }
            ]
        )
        self.temp_chunks = [
            _temp_chunk("钛合金.txt", "TC4 钛合金叶片热等静压工艺参数"),
        ]
        self.temp_index = TemporaryIndex(
            self.temp_chunks, [[0.0, 1.0, 0.0, 0.0]]
        )

    def _retriever(self, **kwargs) -> Retriever:
        retriever = Retriever(collection_name="joint_test", **kwargs)
        retriever._collection = self.collection
        return retriever

    def test_v2_fuses_temp_document_with_base_collection(self):
        retriever = self._retriever(
            enable_hybrid=True,
            enable_rerank=False,
            enable_diversity=False,
        )
        retriever._embed_query = lambda question: [0.0, 1.0, 0.0, 0.0]
        result = retriever.retrieve_with_options(
            "TC4 钛合金热等静压工艺参数",
            top_k=2,
            extra_index=self.temp_index,
        )
        docs = [chunk.doc_name for chunk in result.chunks]
        self.assertIn("[临时上传] 钛合金.txt", docs)
        self.assertIn("库内钢板标准", docs)
        self.assertEqual(result.chunks[0].doc_name, "[临时上传] 钛合金.txt")
        temp_chunk = next(
            chunk
            for chunk in result.chunks
            if chunk.doc_name == "[临时上传] 钛合金.txt"
        )
        self.assertIsNotNone(temp_chunk.vector_score)
        self.assertGreater(temp_chunk.vector_score or 0.0, 0.9)

    def test_v1_merges_temp_vector_results(self):
        retriever = self._retriever(enable_hybrid=False)
        retriever._embed_query = lambda question: [0.0, 1.0, 0.0, 0.0]
        result = retriever.retrieve_with_options(
            "TC4 钛合金热等静压工艺参数",
            top_k=2,
            extra_index=self.temp_index,
        )
        docs = [chunk.doc_name for chunk in result.chunks]
        self.assertIn("[临时上传] 钛合金.txt", docs)
        self.assertEqual(result.chunks[0].doc_name, "[临时上传] 钛合金.txt")

    def test_temp_table_siblings_merge_via_extra_bm25(self):
        header = "| 厚度 | 宽度 | 偏差 |"
        separator = "| --- | --- | --- |"
        base = _temp_chunk(
            "表格.md",
            "\n".join([header, separator, "| 1.2 | 1400 | ±0.09 |"]),
            start_line=10,
            end_line=20,
            chunk_type="table",
            tag="base",
        )
        tail = _temp_chunk(
            "表格.md",
            "| 2.0 | 1400 | ±0.12 |\nTAIL_MARKER",
            start_line=10,
            end_line=20,
            chunk_type="table",
            tag="tail",
        )
        temp_index = TemporaryIndex(
            [base, tail],
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        )
        base_bm25 = BM25Index(
            ids=["base-only"],
            texts=["无关库内片段"],
            metadatas=[{"doc_name": "P", "start_line": 1, "end_line": 2}],
        )
        retrieved = temp_index.vector_search([1.0, 0.0, 0.0, 0.0], top_n=1)[0]
        with patch.object(config, "MAX_CHUNK_CONTEXT_CHARS", 3200):
            merged = Retriever(enable_hybrid=True)._merge_table_siblings(
                base_bm25,
                [retrieved],
                extra_bm25=temp_index.bm25,
            )
        self.assertEqual(len(merged), 1)
        self.assertIn("±0.09", merged[0].text)
        self.assertIn("TAIL_MARKER", merged[0].text)


if __name__ == "__main__":
    unittest.main()
