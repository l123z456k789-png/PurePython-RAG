# -*- coding: utf-8 -*-
"""文档级增量同步测试：新增/未改/修改/删除与 manifest 安全接管。

全部使用临时 Chroma 目录与临时 manifest，不触碰 steel_batch02。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import chromadb
from chromadb.config import Settings

from steelrag.ingest.pipeline import (
    ManifestMissingError,
    delete_document,
    initialize_manifest,
    load_manifest,
    sync_documents,
    upsert_single_document,
)
from steelrag.rag.bm25 import BM25Index, invalidate_bm25_cache
from steelrag.types import Document


class _FakeEmbedder:
    model = "fake-embed"

    def __init__(self) -> None:
        self.calls = 0
        self.embedded_texts: list[str] = []

    def embed_texts(self, texts, *, progress=None, label=""):
        self.calls += 1
        self.embedded_texts.extend(texts)
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vectors.append([round(value / 255.0, 6) for value in digest[:4]])
        return vectors


def _doc(name: str, text: str) -> Document:
    return Document(
        doc_name=name,
        source_file=f"{name}.md",
        text=text,
        metadata={"doc_name": name, "source_file": f"{name}.md", "doc_type": "test"},
    )


def _long_text(marker: str) -> str:
    return f"# {marker}\n\n" + (f"{marker} 冷轧钢板厚度允许偏差与力学性能。" * 60)


class SyncTests(unittest.TestCase):
    def setUp(self) -> None:
        invalidate_bm25_cache()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.client = chromadb.PersistentClient(
            path=str(self.root / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )
        self.manifest = self.root / "manifest_sync_test.json"
        self.embedder = _FakeEmbedder()
        self.doc_a = _doc("doc_a", _long_text("A"))
        self.doc_b = _doc("doc_b", _long_text("B"))

    def tearDown(self) -> None:
        invalidate_bm25_cache()
        try:
            self.client.close()
        except Exception:
            pass
        try:
            self.client.clear_system_cache()
        except Exception:
            pass
        self.tmp.cleanup()

    def _sync(self, documents, **kwargs):
        return sync_documents(
            documents,
            collection_name="sync_test",
            embedder=self.embedder,
            client=self.client,
            manifest_file=self.manifest,
            **kwargs,
        )

    def test_add_then_unchanged_costs_zero_embedding(self):
        first = self._sync([self.doc_a, self.doc_b])
        self.assertEqual(
            (first.added, first.updated, first.deleted, first.unchanged),
            (2, 0, 0, 0),
        )
        self.assertGreater(first.embedded_chunks, 0)
        collection = self.client.get_collection("sync_test")
        self.assertEqual(collection.count(), first.collection_count)

        manifest = load_manifest(self.manifest)
        self.assertEqual(set(manifest["documents"]), {"doc_a", "doc_b"})
        expected_hash = hashlib.sha256(self.doc_a.text.encode("utf-8")).hexdigest()
        self.assertEqual(
            manifest["documents"]["doc_a"]["doc_hash"], expected_hash
        )
        self.assertEqual(manifest["documents"]["doc_a"]["embed_model"], "fake-embed")

        calls_after_first = self.embedder.calls
        second = self._sync([self.doc_a, self.doc_b])
        self.assertEqual(second.unchanged, 2)
        self.assertEqual(second.added, 0)
        self.assertEqual(second.updated, 0)
        self.assertEqual(second.deleted, 0)
        self.assertEqual(self.embedder.calls, calls_after_first)

    def test_modified_document_replaces_old_chunks_and_only_embeds_changed_doc(self):
        self._sync([self.doc_a, self.doc_b])
        collection = self.client.get_collection("sync_test")
        old_ids = set(
            collection.get(where={"doc_name": "doc_a"}, include=[])["ids"]
        )
        calls_before = self.embedder.calls

        changed = _doc("doc_a", _long_text("A2"))
        stats = self._sync([changed, self.doc_b])

        self.assertEqual(stats.updated, 1)
        self.assertEqual(stats.unchanged, 1)
        self.assertEqual(self.embedder.calls, calls_before + 1)
        new_records = collection.get(where={"doc_name": "doc_a"})
        self.assertTrue(old_ids.isdisjoint(set(new_records["ids"])))
        self.assertTrue(any("A2" in text for text in new_records["documents"]))
        self.assertFalse(any("A 冷轧" in text for text in new_records["documents"]))

        index = BM25Index.get("sync_test", collection)
        self.assertTrue(any("A2" in text for text in index.texts))

    def test_deleted_document_is_removed_from_collection_and_manifest(self):
        self._sync([self.doc_a, self.doc_b])
        collection = self.client.get_collection("sync_test")
        self.assertTrue(collection.get(where={"doc_name": "doc_b"}, include=[])["ids"])

        stats = self._sync([self.doc_a])

        self.assertEqual(stats.deleted, 1)
        self.assertEqual(
            collection.get(where={"doc_name": "doc_b"}, include=[])["ids"], []
        )
        self.assertEqual(set(load_manifest(self.manifest)["documents"]), {"doc_a"})

    def test_missing_manifest_on_existing_collection_raises_clear_error(self):
        self._sync([self.doc_a])
        self.manifest.unlink()

        with self.assertRaises(ManifestMissingError) as context:
            self._sync([self.doc_a])
        message = str(context.exception)
        self.assertIn("manifest", message.lower())
        self.assertIn("--init-manifest", message)

    def test_initialize_manifest_adopts_existing_collection_without_embedding(self):
        self._sync([self.doc_a])
        self.manifest.unlink()
        calls_before = self.embedder.calls

        manifest = initialize_manifest(
            "sync_test",
            [self.doc_a],
            client=self.client,
            manifest_file=self.manifest,
            embed_model="fake-embed",
        )
        self.assertEqual(manifest["documents"]["doc_a"]["chunk_count"], 1)
        self.assertEqual(self.embedder.calls, calls_before)

        stats = self._sync([self.doc_a])
        self.assertEqual(stats.unchanged, 1)
        self.assertEqual(self.embedder.calls, calls_before)

    def test_initialize_manifest_does_not_skip_source_doc_missing_from_collection(self):
        self._sync([self.doc_a])
        self.manifest.unlink()
        new_doc = _doc("doc_new", _long_text("NEW"))
        initialize_manifest(
            "sync_test",
            [self.doc_a, new_doc],
            client=self.client,
            manifest_file=self.manifest,
            embed_model="fake-embed",
        )

        stats = self._sync([self.doc_a, new_doc])

        self.assertEqual(stats.added, 1)
        self.assertEqual(stats.unchanged, 1)
        collection = self.client.get_collection("sync_test")
        self.assertTrue(
            collection.get(where={"doc_name": "doc_new"}, include=[])["ids"]
        )

    def test_upsert_and_delete_single_document(self):
        self._sync([self.doc_a])
        calls_before = self.embedder.calls

        added = upsert_single_document(
            "sync_test",
            "doc_c",
            _long_text("C"),
            embedder=self.embedder,
            client=self.client,
            manifest_file=self.manifest,
        )
        self.assertEqual(added.action, "added")
        self.assertGreater(added.embedded_chunks, 0)
        self.assertEqual(self.embedder.calls, calls_before + 1)

        unchanged = upsert_single_document(
            "sync_test",
            "doc_c",
            _long_text("C"),
            embedder=self.embedder,
            client=self.client,
            manifest_file=self.manifest,
        )
        self.assertEqual(unchanged.action, "unchanged")
        self.assertEqual(unchanged.embedded_chunks, 0)
        self.assertEqual(self.embedder.calls, calls_before + 1)

        updated = upsert_single_document(
            "sync_test",
            "doc_c",
            _long_text("C2"),
            embedder=self.embedder,
            client=self.client,
            manifest_file=self.manifest,
        )
        self.assertEqual(updated.action, "updated")
        collection = self.client.get_collection("sync_test")
        self.assertTrue(
            any("C2" in text for text in collection.get(where={"doc_name": "doc_c"})["documents"])
        )

        deleted = delete_document(
            "sync_test",
            "doc_c",
            client=self.client,
            manifest_file=self.manifest,
        )
        self.assertEqual(deleted.action, "deleted")
        self.assertEqual(
            collection.get(where={"doc_name": "doc_c"}, include=[])["ids"], []
        )
        self.assertNotIn("doc_c", load_manifest(self.manifest)["documents"])


if __name__ == "__main__":
    unittest.main()
