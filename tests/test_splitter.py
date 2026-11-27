# -*- coding: utf-8 -*-
"""切分器单元测试。"""

from __future__ import annotations

import unittest

from steelrag.ingest.splitter import split_document
from steelrag.types import Document


def _doc(name: str, text: str) -> Document:
    return Document(
        doc_name=name,
        source_file=f"{name}.md",
        text=text,
        metadata={"doc_name": name, "source_file": f"{name}.md", "doc_type": "test"},
    )


class SplitterTests(unittest.TestCase):
    def test_code_fence_hash_is_not_heading(self):
        text = """# 文档标题

## 章节 A

正文 A。

```python
# 这不是标题，只是代码注释
print("x")
```

### 子章节 A1

正文 A1。
"""
        chunks = split_document(_doc("code_demo", text))
        self.assertTrue(chunks)
        self.assertFalse(any("这不是标题" in chunk.heading_path for chunk in chunks))
        code_chunks = [chunk for chunk in chunks if chunk.chunk_type == "code"]
        self.assertTrue(code_chunks)
        self.assertIn("文档标题", code_chunks[0].heading_path)
        self.assertIn("章节 A", code_chunks[0].heading_path)

    def test_long_table_repeats_header_and_separator(self):
        header = "| 牌号 | C | Mn | Si | P | S |"
        separator = "| --- | --- | --- | --- | --- | --- |"
        rows = [
            f"| B{index:03d}L | ≤0.{index % 10}0 | ≤1.{index % 9}0 | ≤0.50 | ≤0.025 | ≤0.015 |"
            for index in range(1, 61)
        ]
        table = "\n".join([header, separator] + rows)
        text = f"# 产品手册\n\n表12 化学成分\n{table}\n"
        chunks = split_document(
            _doc("table_demo", text),
            max_chars=420,
            target_chars=300,
            min_chars=50,
        )
        table_chunks = [chunk for chunk in chunks if chunk.chunk_type == "table"]
        self.assertGreater(len(table_chunks), 1)
        for chunk in table_chunks:
            self.assertIn("表12 化学成分", chunk.text)
            self.assertIn(header, chunk.text)
            self.assertIn(separator, chunk.text)
            self.assertEqual(chunk.split_strategy, "table_split")

    def test_fragmented_table_header_is_repaired(self):
        text = """# 财务摘要

| 单位：百万元 |     |     |     |
| --- | --- | --- | --- |
本年比上年
|     | 2024年 | 2023年 | 2022年 |
| --- | --- | --- | --- |
增减(%)
| 营业收入 | 322,115 | 344,500 | 367,778 |
| 归母净利润 | 7,362 | 11,944 | 12,187 |
"""
        chunks = split_document(_doc("table_repair", text))
        table_chunks = [chunk for chunk in chunks if chunk.chunk_type == "table"]
        self.assertEqual(len(table_chunks), 1)
        joined = table_chunks[0].text
        for expected in ("单位：百万元", "2024年", "增减(%)", "营业收入", "7,362"):
            self.assertIn(expected, joined)
        self.assertEqual(table_chunks[0].split_strategy, "table_whole")

    def test_no_hash_headings_degrades_to_pseudo_headings(self):
        text = """第一章 总则
为了规范汽车大梁用钢的生产与检验，制定本文件。

4.1 范围
本文件规定了汽车大梁用热连轧钢板及钢带的技术要求。

4.2 力学性能
抗拉强度、屈服强度和断后伸长率应符合表6的规定。

4.3 化学成分
碳、锰、硅、磷、硫等元素含量应符合表3的规定。
"""
        chunks = split_document(_doc("pseudo_demo", text))
        self.assertTrue(chunks)
        self.assertTrue(any("第一章 总则" in chunk.heading_path for chunk in chunks))
        self.assertTrue(any("4.2 力学性能" in chunk.heading_path for chunk in chunks))
        self.assertTrue(
            any(chunk.split_strategy == "pseudo_heading_section" for chunk in chunks)
        )

    def test_line_numbers_are_one_based_and_accurate(self):
        text = "\n".join(
            [
                "# 标题",
                "",
                "第一段第一行",
                "第一段第二行",
                "",
                "第二段",
            ]
        )
        chunks = split_document(_doc("line_demo", text))
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.start_line, 3)
        self.assertEqual(chunk.end_line, 6)
        self.assertIn("第一段第一行", chunk.text)
        self.assertIn("第二段", chunk.text)

    def test_same_heading_in_two_docs_has_distinct_embed_prefix(self):
        doc_a = _doc("docA", "4.2 力学性能\n抗拉强度不小于 700 MPa。")
        doc_b = _doc("docB", "4.2 力学性能\n屈服强度不小于 650 MPa。")
        chunks_a = split_document(doc_a)
        chunks_b = split_document(doc_b)
        self.assertTrue(chunks_a and chunks_b)
        prefix_a = chunks_a[0].embed_text.split("\n", 1)[0]
        prefix_b = chunks_b[0].embed_text.split("\n", 1)[0]
        self.assertIn("docA", prefix_a)
        self.assertIn("docB", prefix_b)
        self.assertNotEqual(prefix_a, prefix_b)
        self.assertIn("4.2 力学性能", prefix_a)


if __name__ == "__main__":
    unittest.main()
