# -*- coding: utf-8 -*-
"""loader 元数据测试：确保规范命名后的文件名仍能解析标准号与年份。"""

from __future__ import annotations

import unittest

from steelrag.ingest.loader import extract_metadata


class StandardNumberTests(unittest.TestCase):
    def test_underscore_prefix_is_normalized(self):
        metadata = extract_metadata("GB_T3280-2015_不锈钢冷轧钢板和钢带")
        self.assertEqual(metadata["standard_no"], "GB/T 3280-2015")

    def test_plain_gb_number_is_supported(self):
        metadata = extract_metadata("GB47367-2026_轧制设备安全技术条件")
        self.assertEqual(metadata["standard_no"], "GB 47367-2026")

    def test_underscore_filename_still_detected_as_standard(self):
        metadata = extract_metadata("GB_T11253-2019_碳素结构钢冷轧钢板及钢带")
        self.assertEqual(metadata["doc_type"], "standard")


class YearTests(unittest.TestCase):
    def test_year_in_paper_name(self):
        metadata = extract_metadata("钢铁2025_冷轧过程乳化液润滑工艺影响分析及应用")
        self.assertEqual(metadata["year"], 2025)

    def test_grade_number_is_not_mistaken_for_year(self):
        metadata = extract_metadata(
            "CN117139842A_2000MPa级热冲压钢酸轧工序激光焊接工艺控制方法"
        )
        self.assertNotIn("year", metadata)

    def test_year_in_old_batch_name_is_kept(self):
        metadata = extract_metadata("11_宝钢股份_2025可持续发展报告ESG")
        self.assertEqual(metadata["year"], 2025)


if __name__ == "__main__":
    unittest.main()
