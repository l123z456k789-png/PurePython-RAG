# -*- coding: utf-8 -*-
"""Streamlit AppTest 冒烟测试：流式、仅检索、降级提示、临时上传挂载/清空。

使用假引擎与假 Embedder，不调用任何外部 API，不写 Chroma。
"""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from steelrag.rag.engine import StreamedAnswer
from steelrag.types import (
    AnswerResult,
    Citation,
    GateDecision,
    RetrievedChunk,
    Timings,
    TokenUsage,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _result(*, rerank_fallback: bool = False) -> AnswerResult:
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        text="06Cr19Ni10 的 Rp0.2 为 205 MPa。",
        metadata={
            "doc_name": "GB_T3280-2015_不锈钢冷轧钢板和钢带",
            "heading_path": "4.2 力学性能",
            "start_line": 1091,
            "end_line": 1137,
            "chunk_type": "table",
        },
        distance=0.1,
        similarity=0.9,
        vector_score=0.9,
        rerank_score=0.8,
    )
    gate = GateDecision(
        grounded=True,
        top_similarity=0.9,
        threshold=0.6,
        reason="Tier-1 通过，允许生成",
        stage="PASS",
        vector_top1=0.9,
        rerank_top1=0.8,
        rerank_threshold=0.15,
        rerank_applied=True,
    )
    return AnswerResult(
        question="问题",
        answer="",
        grounded=True,
        gate=gate,
        citations=[
            Citation(
                index=1,
                doc_name=chunk.doc_name,
                heading_path=chunk.heading_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                similarity=chunk.similarity,
                chunk_type=chunk.chunk_type,
            )
        ],
        retrieved=[chunk],
        timings=Timings(embed_ms=10, retrieve_ms=20, llm_ms=30, total_ms=60),
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        prompt_chars=100,
        model="fake-model",
        rerank_fallback=rerank_fallback,
        rerank_error="RerankError: timeout" if rerank_fallback else None,
    )


class _FakeStream:
    def __init__(self, result: AnswerResult, answer: str) -> None:
        self.result = result
        self._answer = answer
        self._texts = ["流式", "回答", " [1]"]

    @property
    def text_stream(self):
        return iter(self._texts)

    def finish(self) -> AnswerResult:
        self.result.answer = self._answer
        return self.result


class _FakeEngine:
    def __init__(self, *, rerank_fallback: bool = False) -> None:
        self.result = _result(rerank_fallback=rerank_fallback)
        self.stream_calls = 0
        self.answer_calls: list[dict] = []
        self.last_extra_index = None

    def ask_stream(self, question, *, retrieval_only=False, extra_index=None):
        self.stream_calls += 1
        self.last_extra_index = extra_index
        return _FakeStream(self.result, "流式回答 [1]")

    def answer(self, question, *, retrieval_only=False, extra_index=None):
        self.last_extra_index = extra_index
        self.answer_calls.append(
            {"retrieval_only": retrieval_only, "extra_index": extra_index}
        )
        result = self.result
        result.retrieval_only = retrieval_only
        result.answer = "" if retrieval_only else result.answer
        return result


class _FakeEmbedder:
    model = "fake-embed"

    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts, *, progress=None, label=""):
        self.calls += 1
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class AppSmokeTests(unittest.TestCase):
    def _app(self, engine: _FakeEngine, embedder: _FakeEmbedder | None = None):
        app = AppTest.from_file(APP_PATH, default_timeout=30)
        app.session_state["engine_override"] = engine
        if embedder is not None:
            app.session_state["embedder_override"] = embedder
        app.run()
        return app

    def test_streaming_answer_and_rerank_warning(self):
        engine = _FakeEngine(rerank_fallback=True)
        app = self._app(engine)
        app.text_area(key="question").set_value("06Cr19Ni10 的 Rp0.2 是多少？")
        app.button(key="submit").click()
        app.run()

        self.assertEqual(engine.stream_calls, 1)
        self.assertTrue(
            any("精排服务异常" in warning.value for warning in app.warning)
        )
        rendered = "\n".join(item.value for item in app.markdown)
        self.assertIn("流式回答", rendered)
        self.assertEqual(app.session_state["result"].answer, "流式回答 [1]")

    def test_retrieval_only_skips_llm(self):
        engine = _FakeEngine()
        app = self._app(engine)
        app.checkbox(key="retrieval_only").check()
        app.text_area(key="question").set_value("06Cr19Ni10 的 Rp0.2 是多少？")
        app.button(key="submit").click()
        app.run()

        self.assertEqual(engine.stream_calls, 0)
        self.assertEqual(len(engine.answer_calls), 1)
        self.assertTrue(engine.answer_calls[0]["retrieval_only"])
        rendered = "\n".join(item.value for item in app.markdown)
        self.assertIn("仅检索模式", rendered)

    def test_temp_upload_mount_and_clear(self):
        engine = _FakeEngine()
        embedder = _FakeEmbedder()
        app = self._app(engine, embedder)
        app.file_uploader(key="temp_uploader").upload(
            "note.txt",
            "TC4 钛合金叶片热等静压工艺参数。".encode("utf-8"),
            "text/plain",
        )
        app.file_uploader(key="temp_uploader").upload(
            "note.md",
            "# 临时标准\n\n冷轧钢板厚度允许偏差。".encode("utf-8"),
            "text/markdown",
        )
        app.run()
        app.button(key="load_uploads").click()
        app.run()

        temp_docs = app.session_state["temp_docs"]
        self.assertEqual(set(temp_docs), {"note.txt", "note.md"})
        self.assertIsNotNone(app.session_state["temp_index"])
        self.assertGreater(app.session_state["temp_index"].chunk_count, 0)
        rendered = "\n".join(item.value for item in app.markdown)
        self.assertIn("note.txt", rendered)
        self.assertIn("note.md", rendered)

        app.text_area(key="question").set_value("TC4 钛合金工艺是什么？")
        app.button(key="submit").click()
        app.run()
        self.assertIsNotNone(engine.last_extra_index)
        self.assertTrue(
            any(
                name.startswith("[临时上传]")
                for name in engine.last_extra_index.doc_names
            )
        )

        app.button(key="clear_temp").click()
        app.run()
        self.assertEqual(app.session_state["temp_docs"], {})
        self.assertIsNone(app.session_state["temp_index"])

    def test_permanent_mode_warns_for_baseline_collection(self):
        engine = _FakeEngine()
        app = self._app(engine)
        app.checkbox(key="permanent").check()
        app.run()
        self.assertTrue(
            any("评测基线库" in warning.value for warning in app.warning)
        )


if __name__ == "__main__":
    unittest.main()
