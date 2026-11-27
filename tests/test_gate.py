# -*- coding: utf-8 -*-
"""门控与 RAG 编排单元测试。

重点验证：低于阈值时 engine 必须直接拒答，生成器调用次数为 0。
"""

from __future__ import annotations

import unittest

from steelrag.rag.engine import RAGEngine
from steelrag.rag.gate import evaluate_gate
from steelrag.rag.generator import GenerationResult
from steelrag.rag.retriever import RetrievalResult
from steelrag.types import RetrievedChunk, TokenUsage


def _chunk(similarity: float, index: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        text=f"检索片段 {index}",
        metadata={
            "doc_name": "测试文档",
            "heading_path": "4.2 力学性能",
            "start_line": 10,
            "end_line": 20,
            "chunk_type": "text",
        },
        distance=1.0 - similarity,
        similarity=similarity,
    )


class _FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls = 0

    def retrieve(self, question: str, top_k: int | None = None) -> RetrievalResult:
        self.calls += 1
        return RetrievalResult(chunks=list(self.chunks), embed_ms=3.0, retrieve_ms=4.0)


class _FakeGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        self.calls += 1
        return GenerationResult(
            content="基于 [1] 的回答。",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            llm_ms=7.0,
            prompt_chars=500,
            model="fake-model",
        )


class GateTests(unittest.TestCase):
    def test_direct_gate_above_and_below_threshold(self):
        above = evaluate_gate([_chunk(0.80)], threshold=0.45)
        self.assertTrue(above.grounded)
        below = evaluate_gate([_chunk(0.20)], threshold=0.45)
        self.assertFalse(below.grounded)
        self.assertAlmostEqual(below.top_similarity, 0.20)
        empty = evaluate_gate([], threshold=0.45)
        self.assertFalse(empty.grounded)
        self.assertEqual(empty.top_similarity, 0.0)

    def test_engine_allows_above_threshold_and_calls_generator(self):
        retriever = _FakeRetriever([_chunk(0.80)])
        generator = _FakeGenerator()
        engine = RAGEngine(retriever=retriever, generator=generator, threshold=0.45)
        result = engine.answer("BST700L 的碳含量上限是多少？")
        self.assertTrue(result.grounded)
        self.assertEqual(generator.calls, 1)
        self.assertEqual(result.usage.completion_tokens, 20)
        self.assertEqual(result.answer, "基于 [1] 的回答。")
        self.assertEqual(len(result.citations), 1)

    def test_engine_refuses_below_threshold_without_llm_call(self):
        retriever = _FakeRetriever([_chunk(0.20), _chunk(0.18, index=2)])
        generator = _FakeGenerator()
        engine = RAGEngine(retriever=retriever, generator=generator, threshold=0.45)
        result = engine.answer("库外问题：304 奥氏体不锈钢的屈服强度是多少？")
        self.assertFalse(result.grounded)
        self.assertEqual(generator.calls, 0)
        self.assertEqual(result.usage.completion_tokens, 0)
        self.assertEqual(result.usage.prompt_tokens, 0)
        self.assertEqual(result.timings.llm_ms, 0.0)
        self.assertEqual(result.prompt_chars, 0)
        self.assertAlmostEqual(result.gate.top_similarity, 0.20)
        self.assertEqual(len(result.citations), 2)
        self.assertIn("拒绝生成", result.answer)

    def test_engine_refuses_empty_retrieval_without_llm_call(self):
        retriever = _FakeRetriever([])
        generator = _FakeGenerator()
        engine = RAGEngine(retriever=retriever, generator=generator, threshold=0.45)
        result = engine.answer("任意问题")
        self.assertFalse(result.grounded)
        self.assertEqual(generator.calls, 0)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.gate.top_similarity, 0.0)
        self.assertIn("检索结果为空", result.gate.reason)


if __name__ == "__main__":
    unittest.main()
