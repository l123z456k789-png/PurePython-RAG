# -*- coding: utf-8 -*-
"""Markdown 文档加载与轻量元数据提取。

输入是上游 tools/convert_pdfs_to_md.py 已转换好的 .md；
本模块不接触 PDF，也不 import markitdown。
"""

from __future__ import annotations

import re
from pathlib import Path

from steelrag import config
from steelrag.types import Document, Metadata

_STANDARD_RE = re.compile(
    r"(?P<prefix>Q\s*[/_]\s*BQB|GB\s*[/_]\s*T|GB|YB\s*[/_]\s*T|YB|ISO|ASTM|JIS)"
    r"\s*(?P<number>\d+(?:\.\d+)?)"
    r"\s*[-—–－]\s*(?P<year>\d{4})",
    re.IGNORECASE,
)


def _normalize_standard_prefix(prefix: str) -> str:
    compact = re.sub(r"\s+", "", prefix).upper()
    mapping = {
        "QBQB": "Q/BQB",
        "Q_BQB": "Q/BQB",
        "GBT": "GB/T",
        "GB_T": "GB/T",
        "YBT": "Y/BT",
        "YB_T": "Y/BT",
    }
    return mapping.get(compact, compact)


def extract_metadata(doc_name: str, text: str = "") -> Metadata:
    """从文件名/正文提取扁平、标量化的元数据。"""

    metadata: Metadata = {
        "doc_name": doc_name,
        "source_file": f"{doc_name}.md",
    }

    # 年份：优先取文件名中的 20xx；没有再看正文前 2000 字。
    # 排除 "2000MPa" 这类紧跟字母的牌号数值，避免误判年份。
    year_match = re.search(r"(20\d{2})(?![\dA-Za-z])", doc_name)
    if not year_match and text:
        year_match = re.search(r"(20\d{2})\s*年", text[:2000])
    if year_match:
        metadata["year"] = int(year_match.group(1))

    # 标准号：文件名中的 QBQB306-2023 / GBT226-2015 先做前缀规范化。
    standard_match = _STANDARD_RE.search(doc_name)
    if not standard_match:
        standard_match = _STANDARD_RE.search(text[:3000])
    if standard_match:
        prefix = _normalize_standard_prefix(standard_match.group("prefix"))
        metadata["standard_no"] = (
            f"{prefix} {standard_match.group('number')}-{standard_match.group('year')}"
        )

    # 文档类型：只做粗粒度分类，供后续过滤/观测使用。
    if "年度报告" in doc_name:
        doc_type = "annual_report"
    elif "可持续发展" in doc_name or "ESG" in doc_name.upper():
        doc_type = "esg_report"
    elif "产品手册" in doc_name or "手册" in doc_name:
        doc_type = "product_manual"
    elif re.search(r"(QBQB|GBT|GB[/_]\s*T|Q[/_]BQB|GB\s*\d|标准)", doc_name, re.IGNORECASE):
        doc_type = "standard"
    elif "污染防治" in doc_name or "导则" in doc_name:
        doc_type = "policy"
    else:
        doc_type = "other"
    metadata["doc_type"] = doc_type

    if "宝钢" in doc_name or "宝山钢铁" in doc_name:
        metadata["company"] = "宝钢股份"
    elif "生态环境部" in doc_name:
        metadata["company"] = "生态环境部"

    return metadata


def load_documents(raw_md_dir: Path | None = None) -> list[Document]:
    """加载目录下全部非空 .md，按文件名排序。"""

    directory = raw_md_dir or config.RAW_MD_DIR
    if not directory.exists():
        raise FileNotFoundError(
            f"Markdown 目录不存在: {directory}。请先运行 tools/convert_pdfs_to_md.py"
        )

    documents: list[Document] = []
    skipped: list[str] = []
    for path in sorted(directory.glob("*.md")):
        if path.name.startswith("_"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            skipped.append(f"{path.name}（非 UTF-8: {exc}）")
            continue
        if not text.strip():
            skipped.append(f"{path.name}（空文件）")
            continue
        doc_name = path.stem
        documents.append(
            Document(
                doc_name=doc_name,
                source_file=path.name,
                text=text,
                metadata=extract_metadata(doc_name, text),
            )
        )

    if skipped:
        print(f"[WARN] 跳过 {len(skipped)} 个 Markdown：")
        for item in skipped:
            print(f"       - {item}")
    if not documents:
        raise RuntimeError(
            f"{directory} 下没有可用的 .md。请先完成 PDF 转换与体检。"
        )
    return documents
