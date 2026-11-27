# -*- coding: utf-8 -*-
"""批次目录解析与隔离测试：--md-dir 只允许加载目标批次。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from steelrag import config
from steelrag.ingest.loader import load_documents
from steelrag.ingest.pipeline import resolve_md_dir


class ResolveMdDirTests(unittest.TestCase):
    def test_none_falls_back_to_config_raw_md_dir(self):
        self.assertEqual(resolve_md_dir(None), config.RAW_MD_DIR)

    def test_blank_falls_back_to_config_raw_md_dir(self):
        self.assertEqual(resolve_md_dir("   "), config.RAW_MD_DIR)

    def test_relative_path_is_resolved_from_project_root(self):
        # CI 是干净检出，data/raw_md/ 被 .gitignore 排除；用项目内临时目录验证相对路径解析。
        temp_parent = config.PROJECT_ROOT / ".tmp"
        temp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_parent) as tmp:
            relative = Path(tmp).relative_to(config.PROJECT_ROOT).as_posix()
            target = resolve_md_dir(relative)
            expected = Path(tmp).resolve()
            self.assertTrue(target.is_absolute())
            self.assertEqual(target, expected)

    def test_missing_directory_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            resolve_md_dir("data/raw_md/__no_such_batch__")

    def test_file_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.md"
            path.write_text("# x", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                resolve_md_dir(path)


class BatchIsolationTests(unittest.TestCase):
    def test_load_documents_only_reads_target_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "batch_a").mkdir()
            (root / "batch_b").mkdir()
            (root / "batch_a" / "a.md").write_text("# A\n\n批次 A 正文。", encoding="utf-8")
            (root / "batch_b" / "b.md").write_text("# B\n\n批次 B 正文。", encoding="utf-8")

            documents = load_documents(resolve_md_dir(root / "batch_a"))

            self.assertEqual([doc.doc_name for doc in documents], ["a"])

    def test_load_documents_does_not_recurse_into_subdirectories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "nested").mkdir()
            (root / "top.md").write_text("# 顶层\n\n正文。", encoding="utf-8")
            (root / "nested" / "deep.md").write_text("# 深层\n\n正文。", encoding="utf-8")

            documents = load_documents(resolve_md_dir(root))

            self.assertEqual([doc.doc_name for doc in documents], ["top"])


if __name__ == "__main__":
    unittest.main()
