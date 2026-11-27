# -*- coding: utf-8 -*-
"""引擎懒加载、仅检索、Rerank 降级透传与流式生成测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb
from chromadb.config import Settings

from steelrag.rag.engine import RAGEngine
from steelrag.rag.generator import AnswerGenerator, GenerationResult
from steelrag.rag.retriever import RetrievalResult, Retriever
from steelrag.types import RetrievedChunk, TokenUsage


def _chunk(similarity: float = 0.8, *, rerank: float | None = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        text="06Cr19Ni10 的 Rp0.2 为 205 MPa。",
        metadata={
            "doc_name": "测试文档",
            "heading_path": "4.2 力学性能",
            "start_line": 10,
            "end_line": 20,
            "chunk_type": "text",
        },
        distance=1.0 - similarity,
        similarity=similarity,
        vector_score=similarity,
        rerank_score=rerank,
    )


class _FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.calls = 0
        self.last_extra_index = None

    def retrieve_with_options(
        self,
        question,
        top_k=None,
        *,
        vector_threshold=None,
        extra_index=None,
    ):
        self.calls += 1
        self.last_extra_index = extra_index
        return self.result


class _FakeGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, question, chunks):
        self.calls += 1
        return GenerationResult(
            content="基于 [1] 的回答。",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            llm_ms=7.0,
            prompt_chars=500,
            model="fake-model",
        )


class _FakeGenerationStream:
    def __init__(self) -> None:
        self.result = None

    def __iter__(self):
        yield "基于"
        yield " [1]"
        yield " 的回答。"
        self.result = GenerationResult(
            content="基于 [1] 的回答。",
            usage=TokenUsage(prompt_tokens=11, completion_tokens=6, total_tokens=17),
            llm_ms=9.0,
            prompt_chars=321,
            model="fake-stream-model",
        )


class _FakeStreamingGenerator:
    def __init__(self) -> None:
        self.calls = 0

    def stream_generate(self, question, chunks):
        self.calls += 1
        return _FakeGenerationStream()


class _FailingReranker:
    def rerank(self, query, documents):
        raise RuntimeError("rerank timeout")


class LazyAndFallbackTests(unittest.TestCase):
    def test_retrieval_only_works_when_generator_cannot_initialize(self):
        retrieval = RetrievalResult(
            chunks=[_chunk(0.80, rerank=0.50)],
            embed_ms=3.0,
            retrieve_ms=4.0,
            vector_top1=0.80,
            rerank_applied=True,
            rerank_top1=0.50,
        )
        fake_retriever = _FakeRetriever(retrieval)
        with patch(
            "steelrag.rag.engine.AnswerGenerator",
            side_effect=RuntimeError("缺少环境变量 DEEPSEEK_API_KEY"),
        ):
            engine = RAGEngine(
                retriever=fake_retriever,
                generator=None,
                threshold=0.60,
            )
            result = engine.answer("06Cr19Ni10 的 Rp0.2 是多少？", retrieval_only=True)

            self.assertTrue(result.grounded)
            self.assertTrue(result.retrieval_only)
            self.assertEqual(result.answer, "")
            self.assertEqual(result.usage.total_tokens, 0)

            with self.assertRaises(RuntimeError) as context:
                engine.answer("06Cr19Ni10 的 Rp0.2 是多少？")
            self.assertIn("retrieval_only", str(context.exception))

    def test_rerank_fallback_fields_propagate_to_answer_result(self):
        retrieval = RetrievalResult(
            chunks=[_chunk(0.80, rerank=None)],
            embed_ms=3.0,
            retrieve_ms=4.0,
            vector_top1=0.80,
            rerank_applied=False,
            rerank_fallback=True,
            rerank_error="RerankError: timeout",
        )
        engine = RAGEngine(
            retriever=_FakeRetriever(retrieval),
            generator=_FakeGenerator(),
            threshold=0.60,
        )
        result = engine.answer("问题")
        self.assertTrue(result.rerank_fallback)
        self.assertEqual(result.rerank_error, "RerankError: timeout")

    def test_retriever_sets_fallback_when_reranker_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = chromadb.PersistentClient(
                path=tmp, settings=Settings(anonymized_telemetry=False)
            )
            collection = client.create_collection(
                "rerank_fallback_test",
                metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=["a"],
                documents=["表2 厚度允许偏差 1.20~1.60 ±0.09"],
                embeddings=[[1.0, 0.0, 0.0, 0.0]],
                metadatas=[
                    {
                        "doc_name": "D",
                        "heading_path": "表2",
                        "start_line": 289,
                        "end_line": 306,
                        "chunk_type": "table",
                        "standard_no": "GB/T 708-2026",
                    }
                ],
            )
            retriever = Retriever(
                collection_name="rerank_fallback_test",
                chroma_dir=Path(tmp),
                enable_hybrid=True,
                enable_rerank=True,
            )
            retriever._reranker = _FailingReranker()
            result = retriever._retrieve_v2(
                "GB/T 708-2026 厚度允许偏差",
                collection,
                [1.0, 0.0, 0.0, 0.0],
                1,
                0.0,
                vector_threshold=None,
            )
            self.assertFalse(result.rerank_applied)
            self.assertTrue(result.rerank_fallback)
            self.assertIn("timeout", result.rerank_error or "")
            try:
                client.close()
                client.clear_system_cache()
            except Exception:
                pass


class StreamingTests(unittest.TestCase):
    def _stream_chunks(self):
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            prompt_cache_hit_tokens=2,
        )
        return [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="基于"), index=0)],
                usage=None,
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=" [1]"), index=0)],
                usage=None,
            ),
            SimpleNamespace(choices=[], usage=usage),
        ]

    def test_generator_stream_yields_text_and_captures_usage(self):
        captured = {}

        class _Completions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return iter(self_chunks)

        self_chunks = self._stream_chunks()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=_Completions())
        )
        generator = AnswerGenerator(client=fake_client, model="fake-model")

        stream = generator.stream_generate("问题", [_chunk()])
        deltas = list(stream)

        self.assertEqual(deltas, ["基于", " [1]"])
        self.assertTrue(captured["stream"])
        self.assertEqual(captured["stream_options"], {"include_usage": True})
        self.assertIsNotNone(stream.result)
        self.assertEqual(stream.result.content, "基于 [1]")
        self.assertEqual(stream.result.usage.prompt_tokens, 10)
        self.assertEqual(stream.result.usage.completion_tokens, 5)
        self.assertEqual(stream.result.usage.total_tokens, 15)
        self.assertEqual(stream.result.usage.cached_prompt_tokens, 2)
        self.assertEqual(stream.result.model, "fake-model")
        self.assertGreater(stream.result.prompt_chars, 0)

    def test_engine_ask_stream_returns_metadata_before_text(self):
        retrieval = RetrievalResult(
            chunks=[_chunk(0.80, rerank=0.50)],
            embed_ms=3.0,
            retrieve_ms=4.0,
            vector_top1=0.80,
            rerank_applied=True,
            rerank_top1=0.50,
        )
        generator = _FakeStreamingGenerator()
        engine = RAGEngine(
            retriever=_FakeRetriever(retrieval),
            generator=generator,
            threshold=0.60,
        )

        streamed = engine.ask_stream("问题")
        self.assertTrue(streamed.result.grounded)
        self.assertEqual(streamed.result.gate.stage, "PASS")
        self.assertEqual(streamed.result.answer, "")
        self.assertEqual(streamed.result.retrieved[0].chunk_id, "chunk-1")

        self.assertEqual(list(streamed.text_stream), ["基于", " [1]", " 的回答。"])
        final = streamed.finish()
        self.assertEqual(final.answer, "基于 [1] 的回答。")
        self.assertEqual(final.usage.total_tokens, 17)
        self.assertEqual(final.model, "fake-stream-model")
        self.assertEqual(final.timings.llm_ms, 9.0)
        self.assertEqual(generator.calls, 1)

    def test_engine_ask_stream_refusal_has_empty_text_stream(self):
        retrieval = RetrievalResult(
            chunks=[_chunk(0.20, rerank=None)],
            embed_ms=1.0,
            retrieve_ms=2.0,
            vector_top1=0.20,
        )
        engine = RAGEngine(
            retriever=_FakeRetriever(retrieval),
            generator=_FakeStreamingGenerator(),
            threshold=0.60,
        )
        streamed = engine.ask_stream("库外问题")
        self.assertFalse(streamed.result.grounded)
        self.assertEqual(list(streamed.text_stream), [])
        final = streamed.finish()
        self.assertFalse(final.grounded)
        self.assertIn("拒绝生成", final.answer)


if __name__ == "__main__":
    unittest.main()
