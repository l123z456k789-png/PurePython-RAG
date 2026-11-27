# -*- coding: utf-8 -*-
"""标准号元数据过滤的纯函数测试。"""

from __future__ import annotations

import unittest

from steelrag.rag.retriever import extract_standard_filter


class StandardFilterTests(unittest.TestCase):
    def test_normalizes_chinese_standard_number(self):
        self.assertEqual(
            extract_standard_filter("根据 Q/BQB 306—2023，BST700L 的碳含量是多少？"),
            "Q/BQB 306-2023",
        )
        self.assertEqual(
            extract_standard_filter("QBQB306-2023 中 BST700L 的锰上限"),
            "Q/BQB 306-2023",
        )
        self.assertEqual(
            extract_standard_filter("按 GB/T 226-2015 检验"),
            "GB/T 226-2015",
        )

    def test_returns_empty_when_no_standard_number(self):
        self.assertEqual(
            extract_standard_filter("对比宝钢 2024 和 2025 年年度报告摘要"),
            "",
        )


if __name__ == "__main__":
    unittest.main()
