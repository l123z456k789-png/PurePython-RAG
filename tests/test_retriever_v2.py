# -*- coding: utf-8 -*-
"""V2 定向优化单元测试：多标准号、BM25/RRF、防霸榜、双层门控、Prompt 预算。"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from steelrag import config
from steelrag.rag.bm25 import BM25Index, tokenize
from steelrag.rag.gate import evaluate_gate
from steelrag.rag.prompt import build_context
from steelrag.rag.retriever import (
    Retriever,
    extract_standard_filter,
    extract_standard_filters,
    is_multi_doc_query,
    rrf_fuse,
    select_balanced,
    select_with_diversity,
    truncate_table_with_header,
    wants_latest_standard,
)
from steelrag.types import RetrievedChunk


def _chunk(
    chunk_id: str,
    doc_name: str,
    *,
    standard_no: str | None = None,
    similarity: float = 0.5,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    metadata = {
        "doc_name": doc_name,
        "heading_path": "测试章节",
        "start_line": 1,
        "end_line": 2,
        "chunk_type": "text",
    }
    if standard_no is not None:
        metadata["standard_no"] = standard_no
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"{doc_name} 测试片段 {chunk_id}",
        metadata=metadata,
        distance=1.0 - similarity,
        similarity=similarity,
        vector_score=similarity,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


class StandardExtractionV2Tests(unittest.TestCase):
    def test_extracts_all_standards_in_order_and_dedupes(self):
        question = (
            "对比 GB/T 708-2019 和 GB/T 708-2026，"
            "并参考 GB 47367-2026、AQ 2003-2018。"
        )
        self.assertEqual(
            extract_standard_filters(question),
            [
                "GB/T 708-2019",
                "GB/T 708-2026",
                "GB 47367-2026",
                "AQ 2003-2018",
            ],
        )
        self.assertEqual(
            extract_standard_filters(
                "Q/BQB 306—2023 与 QBQB306-2023 是否相同？"
            ),
            ["Q/BQB 306-2023"],
        )
        self.assertEqual(extract_standard_filter(question), "GB/T 708-2019")

    def test_returns_empty_without_standard_number(self):
        self.assertEqual(extract_standard_filters("宝钢 2024 年毛利率"), [])

    def test_query_intent_helpers(self):
        self.assertTrue(is_multi_doc_query("请对比两篇文献分别给出的参数"))
        self.assertFalse(is_multi_doc_query("06Cr19Ni10 的抗拉强度是多少"))
        self.assertTrue(wants_latest_standard("现行冷轧钢板厚度允许偏差标准"))
        self.assertFalse(wants_latest_standard("GB/T 708-2019 的具体条款"))


class TokenizerTests(unittest.TestCase):
    def test_keeps_technical_tokens_and_chinese_ngrams(self):
        tokens = tokenize("06Cr19Ni10 的 Rp0.2 与 PT.A，冷轧钢板 β")
        for expected in ("06cr19ni10", "rp0.2", "pt.a", "β", "冷轧", "轧钢", "钢板"):
            self.assertIn(expected, tokens)


class BM25Tests(unittest.TestCase):
    def test_exact_grade_ranks_target_first(self):
        index = BM25Index(
            ids=["a", "b", "c"],
            texts=[
                "固溶处理 S30408 06Cr19Ni10 205 515 40",
                "固溶处理 S31603 022Cr17Ni12Mo2 180 485 40",
                "冷轧钢板厚度允许偏差表",
            ],
            metadatas=[
                {"doc_name": "A", "standard_no": "GB/T 3280-2015"},
                {"doc_name": "B", "standard_no": "GB/T 3280-2015"},
                {"doc_name": "C", "standard_no": "GB/T 708-2026"},
            ],
        )
        results = index.search("06Cr19Ni10 205 515", top_n=3)
        self.assertEqual(results[0][0], "a")

    def test_allowed_ids_restricts_search(self):
        index = BM25Index(
            ids=["a", "b"],
            texts=["窄钢带 厚度允许偏差", "宽带钢 厚度允许偏差"],
            metadatas=[
                {"doc_name": "A", "standard_no": "GB/T 708-2026"},
                {"doc_name": "B", "standard_no": "GB/T 708-2019"},
            ],
        )
        results = index.search(
            "窄钢带 厚度允许偏差", top_n=5, allowed_ids={"b"}
        )
        self.assertEqual([item[0] for item in results], ["b"])

    def test_standard_family_versions(self):
        index = BM25Index(
            ids=["a", "b"],
            texts=["2019 版", "2026 版"],
            metadatas=[
                {"doc_name": "A", "standard_no": "GB/T 708-2019"},
                {"doc_name": "B", "standard_no": "GB/T 708-2026"},
            ],
        )
        self.assertEqual(
            index.family_versions("GB/T 708-2019"),
            [(2019, "GB/T 708-2019"), (2026, "GB/T 708-2026")],
        )
        self.assertEqual(index.latest_in_family("GB/T 708-2019"), "GB/T 708-2026")

    def test_siblings_for_split_table(self):
        index = BM25Index(
            ids=["a", "b"],
            texts=["表6 窄钢带 前段", "表6 窄钢带 续段"],
            metadatas=[
                {"doc_name": "D", "start_line": 323, "end_line": 403},
                {"doc_name": "D", "start_line": 323, "end_line": 403},
            ],
        )
        siblings = index.siblings("a")
        self.assertEqual(len(siblings), 1)
        self.assertEqual(siblings[0][0], "b")


class FusionAndSelectionTests(unittest.TestCase):
    def test_rrf_fuse_prefers_consistent_candidate(self):
        a = _chunk("a", "doc-a", similarity=0.9)
        b = _chunk("b", "doc-b", similarity=0.8)
        c = _chunk("c", "doc-c", similarity=0.7)
        fused = rrf_fuse([[a, b], [b, a], [b, c]], rrf_k=60)
        self.assertEqual(fused[0].chunk_id, "b")
        self.assertGreater(fused[0].rrf_score or 0, fused[1].rrf_score or 0)

    def test_balanced_selection_gives_each_standard_quota(self):
        candidates = [
            _chunk("19-1", "D19", standard_no="GB/T 708-2019", rrf_score=0.9),
            _chunk("19-2", "D19", standard_no="GB/T 708-2019", rrf_score=0.8),
            _chunk("19-3", "D19", standard_no="GB/T 708-2019", rrf_score=0.7),
            _chunk("26-1", "D26", standard_no="GB/T 708-2026", rrf_score=0.6),
            _chunk("26-2", "D26", standard_no="GB/T 708-2026", rrf_score=0.5),
            _chunk("26-3", "D26", standard_no="GB/T 708-2026", rrf_score=0.4),
        ]
        selected = select_balanced(
            candidates, 5, ["GB/T 708-2019", "GB/T 708-2026"]
        )
        standards = [item.metadata.get("standard_no") for item in selected]
        self.assertEqual(len(selected), 5)
        self.assertGreaterEqual(standards.count("GB/T 708-2019"), 2)
        self.assertGreaterEqual(standards.count("GB/T 708-2026"), 2)

    def test_diversity_prefers_other_high_relevance_docs(self):
        candidates = [
            _chunk("a1", "A", rerank_score=0.90),
            _chunk("a2", "A", rerank_score=0.85),
            _chunk("a3", "A", rerank_score=0.80),
            _chunk("a4", "A", rerank_score=0.75),
            _chunk("a5", "A", rerank_score=0.70),
            _chunk("b1", "B", rerank_score=0.40),
            _chunk("c1", "C", rerank_score=0.36),
        ]
        selected = select_with_diversity(candidates, 5)
        docs = [item.doc_name for item in selected]
        self.assertEqual(len(selected), 5)
        self.assertLessEqual(docs.count("A"), 3)
        self.assertIn("B", docs)
        self.assertIn("C", docs)

    def test_diversity_does_not_force_low_relevance_docs(self):
        candidates = [
            _chunk(f"a{i}", "A", rerank_score=0.90 - i * 0.05)
            for i in range(5)
        ] + [_chunk("b1", "B", rerank_score=0.20)]
        selected = select_with_diversity(candidates, 5)
        self.assertEqual([item.doc_name for item in selected], ["A"] * 5)

    def test_multi_doc_query_uses_two_per_doc_cap(self):
        candidates = [
            _chunk("a1", "A", rerank_score=0.95),
            _chunk("a2", "A", rerank_score=0.90),
            _chunk("b1", "B", rerank_score=0.85),
            _chunk("b2", "B", rerank_score=0.80),
            _chunk("c1", "C", rerank_score=0.60),
            _chunk("a3", "A", rerank_score=0.55),
        ]
        selected = select_with_diversity(candidates, 5, max_per_doc=2)
        docs = [item.doc_name for item in selected]
        self.assertEqual(len(selected), 5)
        self.assertLessEqual(docs.count("A"), 2)
        self.assertLessEqual(docs.count("B"), 2)
        self.assertIn("C", docs)


class GateV2Tests(unittest.TestCase):
    def test_tier1_vector_reject(self):
        chunks = [_chunk("a", "A", similarity=0.59, rerank_score=0.99)]
        gate = evaluate_gate(
            chunks,
            threshold=0.60,
            rerank_threshold=0.15,
            vector_top1=0.59,
            rerank_applied=False,
        )
        self.assertFalse(gate.grounded)
        self.assertEqual(gate.stage, "REJECT_VECTOR")

    def test_tier2_rerank_reject(self):
        chunks = [_chunk("a", "A", similarity=0.70, rerank_score=0.10)]
        gate = evaluate_gate(
            chunks,
            threshold=0.60,
            rerank_threshold=0.15,
            vector_top1=0.70,
            rerank_top1=0.10,
            rerank_applied=True,
        )
        self.assertFalse(gate.grounded)
        self.assertEqual(gate.stage, "REJECT_RERANK")

    def test_both_tiers_pass(self):
        chunks = [_chunk("a", "A", similarity=0.70, rerank_score=0.20)]
        gate = evaluate_gate(
            chunks,
            threshold=0.60,
            rerank_threshold=0.15,
            vector_top1=0.70,
            rerank_top1=0.20,
            rerank_applied=True,
        )
        self.assertTrue(gate.grounded)
        self.assertEqual(gate.stage, "PASS")


class TableHeaderTruncationTests(unittest.TestCase):
    def test_long_table_keeps_caption_header_and_both_ends(self):
        caption = "表99 超长测试表"
        header = "| 牌号 | C | Mn | Si | P | S |"
        separator = "| --- | --- | --- | --- | --- | --- |"
        rows = [
            f"| R{index:03d} | 0.{index % 10} | 1.{index % 9} | 0.50 | 0.025 | 0.015 |"
            for index in range(100)
        ]
        text = "\n".join([caption, header, separator] + rows)

        truncated = truncate_table_with_header(text, max_chars=600)

        self.assertLessEqual(len(truncated), 600)
        self.assertIn(caption, truncated)
        self.assertIn(header, truncated)
        self.assertIn(separator, truncated)
        self.assertIn("R000", truncated)
        self.assertIn("R099", truncated)
        self.assertIn("省略", truncated)

    def test_merge_table_siblings_does_not_drop_header(self):
        caption = "表3 规定最小屈服强度宽钢带的厚度允许偏差"
        header = "| 厚度 |  | ≤1200 | >1200~1500 | >1500 |"
        separator = "| --- | --- | --- | --- | --- |"
        base_rows = [
            f"| >{index / 100:.2f}~{(index + 1) / 100:.2f} |  | ±0.0{index % 10} | "
            f"±0.0{(index + 1) % 10} | ±0.1{index % 10} |"
            for index in range(30)
        ]
        tail_rows = [
            f"| >{index / 100 + 1:.2f}~{(index + 1) / 100 + 1:.2f} |  | ±0.2{index % 10} | "
            f"±0.2{(index + 1) % 10} | ±0.3{index % 10} |"
            for index in range(12)
        ]
        base_text = "\n".join([caption, header, separator] + base_rows)
        tail_text = "\n".join(tail_rows)
        metadata = {
            "doc_name": "D",
            "heading_path": "表3",
            "start_line": 323,
            "end_line": 403,
            "chunk_type": "table",
        }
        bm25 = BM25Index(
            ids=["base", "tail"],
            texts=[base_text, tail_text],
            metadatas=[metadata, metadata],
        )
        chunk = RetrievedChunk(
            chunk_id="base",
            text=base_text,
            metadata=metadata,
            distance=0.1,
            similarity=0.9,
            vector_score=0.9,
        )

        with patch.object(config, "MAX_CHUNK_CONTEXT_CHARS", 700):
            merged = Retriever(enable_hybrid=True)._merge_table_siblings(
                bm25, [chunk]
            )

        self.assertEqual(len(merged), 1)
        text = merged[0].text
        self.assertLessEqual(len(text), 700)
        self.assertTrue(text.startswith(caption))
        self.assertIn(header, text)
        self.assertIn(separator, text)
        self.assertIn(base_rows[0], text)
        self.assertIn(tail_rows[-1], text)
        self.assertIn("省略", text)


class PromptBudgetTests(unittest.TestCase):
    def test_large_table_chunk_is_not_truncated(self):
        text = "表6 窄钢带的厚度允许偏差\n" + ("数据行" * 1000) + "\nTAIL_MARKER"
        context = build_context([
            RetrievedChunk(
                chunk_id="a",
                text=text,
                metadata={"doc_name": "A", "heading_path": "表6", "start_line": 1,
                          "end_line": 2, "chunk_type": "table"},
                distance=0.1,
                similarity=0.9,
            )
        ])
        self.assertIn("TAIL_MARKER", context)
        self.assertNotIn("片段过长，已截断", context)

    def test_five_full_chunks_fit_total_budget(self):
        chunks = []
        for index in range(5):
            text = f"CHUNK_{index}_START\n" + ("表数据" * 1000) + f"\nCHUNK_{index}_END"
            chunks.append(RetrievedChunk(
                chunk_id=f"c{index}",
                text=text,
                metadata={"doc_name": f"D{index}", "heading_path": "表",
                          "start_line": 1, "end_line": 2, "chunk_type": "table"},
                distance=0.1,
                similarity=0.9,
            ))
        context = build_context(chunks)
        for index in range(5):
            self.assertIn(f"CHUNK_{index}_END", context)


if __name__ == "__main__":
    unittest.main()
