# -*- coding: utf-8 -*-
"""BM25 缓存失效测试：同条数替换文档不能命中脏索引。"""

from __future__ import annotations

import unittest

from steelrag.rag.bm25 import BM25Index, invalidate_bm25_cache


class _FakeCollection:
    def __init__(self, records: list[tuple[str, str, dict]]) -> None:
        self.records = records

    def count(self) -> int:
        return len(self.records)

    def get(self, include=None):
        include = list(include or [])
        ids = [item[0] for item in self.records]
        result = {"ids": ids}
        if "documents" in include or not include:
            result["documents"] = [item[1] for item in self.records]
        if "metadatas" in include or not include:
            result["metadatas"] = [item[2] for item in self.records]
        return result


def _meta(name: str = "D") -> dict:
    return {"doc_name": name, "start_line": 1, "end_line": 2}


class BM25CacheTests(unittest.TestCase):
    def setUp(self) -> None:
        invalidate_bm25_cache()

    def tearDown(self) -> None:
        invalidate_bm25_cache()

    def test_same_count_but_changed_ids_rebuilds(self):
        collection = _FakeCollection(
            [("a", "旧索引 06Cr19Ni10", _meta())]
        )
        first = BM25Index.get("cache_test", collection)
        self.assertIn("旧索引", first.texts[0])

        collection.records = [("b", "新索引 022Cr17Ni12Mo2", _meta())]
        second = BM25Index.get("cache_test", collection)

        self.assertIsNot(first, second)
        self.assertIn("新索引", second.texts[0])
        self.assertNotIn("旧索引", second.texts[0])

    def test_explicit_invalidation_forces_rebuild(self):
        collection = _FakeCollection(
            [("a", "第一版内容", _meta())]
        )
        first = BM25Index.get("cache_invalidate", collection)
        invalidate_bm25_cache("cache_invalidate")
        second = BM25Index.get("cache_invalidate", collection)

        self.assertIsNot(first, second)
        self.assertEqual(second.texts, ["第一版内容"])

    def test_unchanged_collection_reuses_cache(self):
        collection = _FakeCollection([("a", "稳定内容", _meta())])
        first = BM25Index.get("cache_stable", collection)
        second = BM25Index.get("cache_stable", collection)
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
