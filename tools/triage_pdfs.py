#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SteelRAG 只读体检工具：扫描 PDF 语料，判断文本可提取性并自动归类。

严格只读：本脚本不修改、不移动、不删除任何现有文件，也不触碰
``steelrag`` 核心包与运行期依赖。默认只在终端输出 Markdown 汇总表；
只有显式传入 ``--json`` 时才会新建一个结果文件。

分类规则（按抽样页的「页均有效字符数」）：
    text_ok             >= 200  可直接文本提取
    low_text_or_mixed   30 ~ 200  可能是图表密集手册或双层混合
    scanned_ocr          < 30   纯扫描件（需要 OCR）

抽样策略：默认取前 10 页，再从中段均匀补抽 10 页（必含正中页），
避免「前言目录正常、正文全是图」的文档被误判。

用法：
    python tools/triage_pdfs.py
    python tools/triage_pdfs.py --root data/SteelRAG_data --root data/raw_pdf
    python tools/triage_pdfs.py --sample-first 10 --sample-extra 10
    python tools/triage_pdfs.py --full-names
    python tools/triage_pdfs.py --json reports/triage_pdfs.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ROOTS = (
    PROJECT_ROOT / "data" / "SteelRAG_data",
    PROJECT_ROOT / "data" / "raw_pdf",
)

# 分类阈值（页均有效字符数）
TEXT_OK_MIN = 200.0
LOW_TEXT_MIN = 30.0

# 抽样参数
SAMPLE_FIRST = 10
SAMPLE_EXTRA = 10

# 有效字符少于该值的页视为「空页」
BLANK_PAGE_CHARS = 5

# 乱码判定阈值（占非空白字符的比例）
GARBLE_RATIO = 0.02
MOJIBAKE_MIN_HITS = 20
MOJIBAKE_RATIO = 0.003

# 典型乱码串：UTF-8 被按 GBK/Latin-1 反复解码后的残留
MOJIBAKE_TOKENS = ("锟斤拷", "Ã", "Â", "â€", "ï¿½", "Ð", "Ñ")

# 未映射字形的典型形态：pypdf 在缺少 ToUnicode 时退回字形名，如 /G21/G22
GLYPH_NAME_RE = re.compile(r"/G[0-9A-F]{2,4}(?![0-9A-Za-z])")
GLYPH_NAME_MIN_HITS = 50

CLASS_LABELS = ("text_ok", "low_text_or_mixed", "scanned_ocr")
CLASS_TITLES = {
    "text_ok": "text_ok（可直接提取）",
    "low_text_or_mixed": "low_text_or_mixed（混合/图表密集）",
    "scanned_ocr": "scanned_ocr（纯扫描件）",
    "encrypted": "encrypted（需密码，无法统计）",
    "error": "error（读取失败）",
}


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------


@dataclass
class FileReport:
    root_label: str
    root: str
    path: str
    name: str
    size_bytes: int
    page_count: int = 0
    sampled_pages: list[int] = field(default_factory=list)
    avg_chars: float = 0.0
    median_chars: float = 0.0
    max_chars: int = 0
    blank_pages: int = 0
    encrypted: bool = False
    needs_password: bool = False
    garbled: bool = False
    garble_notes: list[str] = field(default_factory=list)
    label: str = "error"
    note: str = ""
    elapsed_sec: float = 0.0
    sha256: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)


# --------------------------------------------------------------------------
# 文本统计
# --------------------------------------------------------------------------


def count_valid_chars(text: str) -> tuple[int, int, int, int]:
    """返回 (有效字符, 替换符, 私用区字符, 控制符)。

    有效字符 = 非空白，且不属于 Co/Cn/Cc/Cf/Cs 的字符。PDF 里字形缺失
    时常见 U+FFFD 和私用区码位，这两类单独计数用于乱码判定。
    """
    valid = 0
    replacement = 0
    private_use = 0
    controls = 0
    for ch in text:
        if ch == "\ufffd":
            replacement += 1
            continue
        if ch.isspace():
            continue
        category = unicodedata.category(ch)
        if category == "Co":
            private_use += 1
            continue
        if category in ("Cc", "Cf", "Cn", "Cs"):
            controls += 1
            continue
        valid += 1
    return valid, replacement, private_use, controls


def sample_page_indices(page_count: int, first: int, extra: int) -> list[int]:
    """前 first 页 + 中段均匀抽样 extra 页（必含正中页）。"""
    if page_count <= 0:
        return []
    head_count = min(first, page_count)
    indices = list(range(head_count))
    if page_count > head_count and extra > 0:
        tail = list(range(head_count, page_count))
        step = max(len(tail) / extra, 1.0)
        picked = [tail[min(int(i * step), len(tail) - 1)] for i in range(extra)]
        indices.extend(picked)
        # 正中页单独保底，避免「目录正常、正文全图」的样本偏差
        middle = page_count // 2
        if middle >= head_count:
            indices.append(middle)
    return sorted({i for i in indices if 0 <= i < page_count})


def join_text(chunks: list[str]) -> str:
    return "\n".join(chunks)


def garble_notes_for(text: str) -> tuple[bool, list[str]]:
    """基于抽样文本判断是否存在大面积乱码。"""
    valid, replacement, private_use, controls = count_valid_chars(text)
    denom = max(valid + replacement + private_use + controls, 1)
    notes: list[str] = []

    if replacement / denom > GARBLE_RATIO:
        notes.append(f"U+FFFD 替换符 {replacement} 个（{replacement / denom:.1%}）")
    if private_use / denom > GARBLE_RATIO:
        notes.append(f"私用区字形 {private_use} 个（{private_use / denom:.1%}）")
    if controls / denom > GARBLE_RATIO:
        notes.append(f"异常控制符 {controls} 个（{controls / denom:.1%}）")

    mojibake = sum(text.count(token) for token in MOJIBAKE_TOKENS)
    if mojibake >= MOJIBAKE_MIN_HITS and mojibake / denom > MOJIBAKE_RATIO:
        notes.append(f"疑似编码错乱串 {mojibake} 处（{mojibake / denom:.1%}）")

    # pypdf 在缺 ToUnicode 时会把每个字输出成 /Gxx 字形名，字符数虚高但不可读
    glyph_names = len(GLYPH_NAME_RE.findall(text))
    if glyph_names >= GLYPH_NAME_MIN_HITS and glyph_names / denom > GARBLE_RATIO:
        notes.append(f"未映射字形名 {glyph_names} 个（{glyph_names / denom:.1%}）")

    return bool(notes), notes


# --------------------------------------------------------------------------
# PDF 后端
# --------------------------------------------------------------------------


class PdfBackend:
    """统一的最小读取接口，便于 pymupdf / pypdf 互换。"""

    name = "?"

    def read(self, path: Path, first: int, extra: int) -> dict:
        raise NotImplementedError


class PyMuPDFBackend(PdfBackend):
    name = "pymupdf"

    def __init__(self) -> None:
        import pymupdf  # 局部导入，缺库时便于降级

        self._mupdf = pymupdf
        # 屏蔽 MuPDF 对坏文件的 stderr 刷屏，避免淹没汇总表。
        try:
            pymupdf.TOOLS.mupdf_display_errors(False)
            pymupdf.TOOLS.mupdf_display_warnings(False)
        except Exception:
            pass

    def read(self, path: Path, first: int, extra: int) -> dict:
        doc = self._mupdf.open(str(path))
        try:
            page_count = int(doc.page_count)
            encrypted = bool(doc.is_encrypted)
            needs_password = False
            if bool(doc.needs_pass):
                # 仅有 owner 密码的文档用空口令即可解锁
                needs_password = not bool(doc.authenticate(""))
            if needs_password:
                return {
                    "page_count": page_count,
                    "encrypted": True,
                    "needs_password": True,
                    "chunks": [],
                    "page_chars": [],
                    "page_errors": {},
                }

            indices = sample_page_indices(page_count, first, extra)
            chunks: list[str] = []
            page_chars: list[int] = []
            page_errors: dict[int, str] = {}
            for index in indices:
                try:
                    text = doc.load_page(index).get_text("text")
                except Exception as exc:  # 单页损坏不应中断整份文档
                    page_errors[index] = f"{type(exc).__name__}: {exc}"
                    text = ""
                chunks.append(text)
                page_chars.append(count_valid_chars(text)[0])

            return {
                "page_count": page_count,
                "encrypted": encrypted,
                "needs_password": False,
                "chunks": chunks,
                "page_chars": page_chars,
                "page_errors": page_errors,
            }
        finally:
            doc.close()


class PyPDFBackend(PdfBackend):
    name = "pypdf"

    def __init__(self) -> None:
        import logging

        from pypdf import PdfReader

        # pypdf 对坏文件会刷大量 "Ignoring wrong pointing object" 之类的日志
        logging.getLogger("pypdf").setLevel(logging.ERROR)
        self._reader_cls = PdfReader

    def read(self, path: Path, first: int, extra: int) -> dict:
        reader = self._reader_cls(str(path))
        page_count = 0
        try:
            page_count = len(reader.pages)
        except Exception:
            page_count = 0

        encrypted = bool(reader.is_encrypted)
        if encrypted:
            try:
                unlocked = bool(reader.decrypt(""))
            except Exception:
                unlocked = False
            if not unlocked:
                return {
                    "page_count": page_count,
                    "encrypted": True,
                    "needs_password": True,
                    "chunks": [],
                    "page_chars": [],
                    "page_errors": {},
                }

        indices = sample_page_indices(page_count, first, extra)
        chunks: list[str] = []
        page_chars: list[int] = []
        page_errors: dict[int, str] = {}
        for index in indices:
            try:
                text = reader.pages[index].extract_text() or ""
            except Exception as exc:
                page_errors[index] = f"{type(exc).__name__}: {exc}"
                text = ""
            chunks.append(text)
            page_chars.append(count_valid_chars(text)[0])

        return {
            "page_count": page_count,
            "encrypted": encrypted,
            "needs_password": False,
            "chunks": chunks,
            "page_chars": page_chars,
            "page_errors": page_errors,
        }


def pick_backend(preferred: str) -> PdfBackend:
    order = ["pymupdf", "pypdf"] if preferred == "auto" else [preferred]
    errors: list[str] = []
    for name in order:
        try:
            if name == "pymupdf":
                return PyMuPDFBackend()
            if name == "pypdf":
                return PyPDFBackend()
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "找不到可用的 PDF 读取库（pymupdf / pypdf）。\n  "
        + "\n  ".join(errors)
        + "\n请先安装依赖，本脚本不会自动改动环境。"
    )


# --------------------------------------------------------------------------
# 单文件体检
# --------------------------------------------------------------------------


def classify(avg_chars: float) -> str:
    if avg_chars >= TEXT_OK_MIN:
        return "text_ok"
    if avg_chars >= LOW_TEXT_MIN:
        return "low_text_or_mixed"
    return "scanned_ocr"


def triage_pdf(
    backend: PdfBackend,
    path: Path,
    root: Path,
    root_label: str,
    first: int,
    extra: int,
) -> FileReport:
    report = FileReport(
        root_label=root_label,
        root=str(root),
        path=str(path),
        name=path.name,
        size_bytes=path.stat().st_size,
    )
    started = time.perf_counter()
    try:
        data = backend.read(path, first, extra)
    except Exception as exc:
        report.label = "error"
        report.note = f"{type(exc).__name__}: {exc}"
        report.elapsed_sec = time.perf_counter() - started
        return report

    report.page_count = data["page_count"]
    report.encrypted = data["encrypted"]
    report.needs_password = data["needs_password"]
    page_chars: list[int] = data["page_chars"]
    report.sampled_pages = sample_page_indices(report.page_count, first, extra)

    if data["needs_password"]:
        report.label = "encrypted"
        report.sampled_pages = []
        report.note = "需要密码，跳过抽样"
        report.elapsed_sec = time.perf_counter() - started
        return report

    if not page_chars:
        report.label = "error"
        report.note = report.note or "没有可抽样的页面"
        report.elapsed_sec = time.perf_counter() - started
        return report

    report.avg_chars = sum(page_chars) / len(page_chars)
    report.median_chars = float(statistics.median(page_chars))
    report.max_chars = max(page_chars)
    report.blank_pages = sum(1 for c in page_chars if c < BLANK_PAGE_CHARS)
    report.label = classify(report.avg_chars)

    garbled, notes = garble_notes_for(join_text(data["chunks"]))
    report.garbled = garbled
    report.garble_notes = notes

    if data["page_errors"]:
        failed = len(data["page_errors"])
        report.note = f"{failed} 个抽样页解析失败"
    report.elapsed_sec = time.perf_counter() - started
    return report


def iter_pdfs(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )


def fill_hashes(reports: list[FileReport]) -> None:
    """仅对大小重复的文件计算 sha256，用最小代价识别内容重复。"""
    by_size: dict[int, list[FileReport]] = {}
    for report in reports:
        by_size.setdefault(report.size_bytes, []).append(report)
    for group in by_size.values():
        if len(group) < 2:
            continue
        for report in group:
            try:
                with open(report.path, "rb") as handle:
                    report.sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            except OSError:
                pass


# --------------------------------------------------------------------------
# 终端渲染（Markdown 表格，按东亚显示宽度对齐）
# --------------------------------------------------------------------------


def display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text
    )


def truncate_display(text: str, limit: int) -> str:
    if display_width(text) <= limit:
        return text
    ellipsis = "…"
    keep_head = limit - 14
    head, tail = "", ""
    width = 0
    for ch in text:
        step = display_width(ch)
        if width + step > keep_head:
            break
        head += ch
        width += step
    width = 0
    for ch in reversed(text):
        step = display_width(ch)
        if width + step > 12:
            break
        tail = ch + tail
        width += step
    return f"{head}{ellipsis}{tail}"


def pad(text: str, width: int, align: str) -> str:
    gap = max(width - display_width(text), 0)
    return (" " * gap + text) if align == "right" else (text + " " * gap)


def print_table(headers: list[str], rows: list[list[str]], aligns: list[str]) -> None:
    widths = [
        max([display_width(headers[i])] + [display_width(row[i]) for row in rows])
        for i in range(len(headers))
    ]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            pad(cell, widths[i], aligns[i]) for i, cell in enumerate(cells)
        ) + " |"

    print(line(headers))
    print("|" + "|".join("-" * (widths[i] + 2) for i in range(len(headers))) + "|")
    for row in rows:
        print(line(row))


# --------------------------------------------------------------------------
# 汇总与对比
# --------------------------------------------------------------------------


def class_stats(reports: list[FileReport]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for label in CLASS_LABELS + ("encrypted", "error"):
        group = [r for r in reports if r.label == label]
        if not group and label not in CLASS_LABELS:
            continue
        stats[label] = {
            "files": len(group),
            "pages": sum(r.page_count for r in group),
            "mb": sum(r.size_mb for r in group),
        }
    return stats


def print_detail_table(reports: list[FileReport], limit: int) -> None:
    rows: list[list[str]] = []
    for index, r in enumerate(reports, 1):
        name = r.name if limit <= 0 else truncate_display(r.name, limit)
        if r.label in ("error", "encrypted"):
            avg = "-"
            blank = "-"
        else:
            avg = f"{r.avg_chars:.1f}"
            blank = f"{r.blank_pages}/{len(r.sampled_pages)}"
        encrypt = "是" if r.needs_password else ("仅限制" if r.encrypted else "否")
        garble = "是" if r.garbled else "否"
        if r.note and r.label in ("error", "encrypted"):
            garble = "-"
        rows.append(
            [
                str(index),
                r.root_label,
                name,
                f"{r.size_mb:.2f}",
                str(r.page_count) if r.page_count else "-",
                str(len(r.sampled_pages)) if r.sampled_pages else "-",
                avg,
                blank,
                encrypt,
                garble,
                r.label,
            ]
        )
    print_table(
        ["#", "源", "文件", "MB", "页数", "抽样", "页均字符", "空页", "加密", "乱码", "分类"],
        rows,
        ["right", "center", "left", "right", "right", "right", "right", "center", "center", "center", "left"],
    )


def print_class_summary(reports: list[FileReport]) -> None:
    stats = class_stats(reports)
    total_files = len(reports) or 1
    total_pages = sum(r.page_count for r in reports)
    total_mb = sum(r.size_mb for r in reports)
    rows: list[list[str]] = []
    for label in CLASS_LABELS + ("encrypted", "error"):
        if label not in stats:
            continue
        item = stats[label]
        rows.append(
            [
                CLASS_TITLES.get(label, label),
                str(int(item["files"])),
                f"{item['files'] / total_files:.0%}",
                str(int(item["pages"])),
                f"{item['mb']:.2f}",
                f"{item['mb'] / total_mb:.0%}" if total_mb else "-",
            ]
        )
    rows.append(
        [
            "**合计**",
            f"**{len(reports)}**",
            "100%",
            f"**{total_pages}**",
            f"**{total_mb:.2f}**",
            "100%",
        ]
    )
    print_table(
        ["分类", "文件数", "数量占比", "总页数", "总大小(MB)", "大小占比"],
        rows,
        ["left", "right", "right", "right", "right", "right"],
    )


def print_root_summary(reports: list[FileReport], roots: list[tuple[str, Path]]) -> None:
    rows: list[list[str]] = []
    for label, root in roots:
        group = [r for r in reports if r.root_label == label]
        counts = {name: 0 for name in CLASS_LABELS}
        for r in group:
            if r.label in counts:
                counts[r.label] += 1
        enc = sum(1 for r in group if r.needs_password)
        bad = sum(1 for r in group if r.garbled)
        rows.append(
            [
                label,
                str(root.relative_to(PROJECT_ROOT)) if root.is_relative_to(PROJECT_ROOT) else str(root),
                str(len(group)),
                str(sum(r.page_count for r in group)),
                f"{sum(r.size_mb for r in group):.2f}",
                str(counts["text_ok"]),
                str(counts["low_text_or_mixed"]),
                str(counts["scanned_ocr"]),
                str(enc),
                str(bad),
            ]
        )
    print_table(
        ["源", "目录", "文件数", "总页数", "总大小(MB)", "text_ok", "mixed", "scanned", "需密码", "乱码"],
        rows,
        ["center", "left", "right", "right", "right", "right", "right", "right", "right", "right"],
    )


def print_cross_comparison(reports: list[FileReport], roots: list[tuple[str, Path]]) -> None:
    by_name: dict[str, dict[str, FileReport]] = {}
    for r in reports:
        by_name.setdefault(r.name, {})[r.root_label] = r

    labels = [label for label, _ in roots]
    shared = [
        (name, hits)
        for name, hits in by_name.items()
        if all(label in hits for label in labels)
    ]
    if shared:
        print(f"同名文件（{len(shared)} 组，字段为「页数 / 页均字符」）：\n")
        rows: list[list[str]] = []
        for name, hits in sorted(shared, key=lambda kv: kv[0]):
            cells = [truncate_display(name, 46)]
            for label in labels:
                r = hits[label]
                cells.append(f"{r.page_count} / {r.avg_chars:.0f}")
            same_pages = len({hits[label].page_count for label in labels}) == 1
            same_chars = len(
                {round(hits[label].avg_chars, 1) for label in labels}
            ) == 1
            cells.append("一致" if same_pages and same_chars else "有差异")
            rows.append(cells)
        print_table(
            ["文件"] + [f"{label} 页数/字符" for label in labels] + ["结论"],
            rows,
            ["left"] + ["right"] * len(labels) + ["center"],
        )
    else:
        print("两个目录之间没有同名 PDF。")

    hashed = [r for r in reports if r.sha256]
    dup_groups: dict[str, list[FileReport]] = {}
    for r in hashed:
        dup_groups.setdefault(r.sha256, []).append(r)
    dups = [group for group in dup_groups.values() if len(group) > 1]
    if dups:
        print(f"\n内容完全相同（sha256 相同）的分组：{len(dups)} 组\n")
        for group in dups:
            names = "、".join(f"[{r.root_label}] {r.name}" for r in group)
            print(f"- {names}")


def print_garble_detail(reports: list[FileReport]) -> None:
    flagged = [r for r in reports if r.garbled and r.garble_notes]
    if not flagged:
        return
    rows = [
        [
            r.root_label,
            truncate_display(r.name, 46),
            f"{r.avg_chars:.0f}",
            r.label,
            "；".join(r.garble_notes),
        ]
        for r in flagged
    ]
    print_table(
        ["源", "文件", "页均字符", "分类", "判定依据"],
        rows,
        ["center", "left", "right", "left", "left"],
    )


def print_notes(reports: list[FileReport]) -> None:
    notes: list[str] = []

    risky = [r for r in reports if r.label == "text_ok" and r.garbled]
    if risky:
        notes.append(
            f"{len(risky)} 份文档文本量达标但乱码比例偏高，提取后需人工抽查："
            + "、".join(r.name for r in risky[:5])
            + ("…" if len(risky) > 5 else "")
        )

    locked = [r for r in reports if r.needs_password]
    if locked:
        notes.append(f"{len(locked)} 份文档需要密码，未统计内容。")

    broken = [r for r in reports if r.label == "error"]
    if broken:
        notes.append(
            f"{len(broken)} 份文档读取失败："
            + "；".join(f"{r.name}（{r.note}）" for r in broken[:3])
        )

    blanks = [r for r in reports if r.sampled_pages and r.blank_pages == len(r.sampled_pages)]
    if blanks:
        notes.append(
            f"{len(blanks)} 份文档抽样页全为空，优先送 OCR："
            + "、".join(r.name for r in blanks[:5])
        )

    if notes:
        print("\n提示：")
        for note in notes:
            print(f"- {note}")


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="只读扫描 PDF 语料并输出 Markdown 体检表",
    )
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="待扫描目录，可重复；默认 data/SteelRAG_data 与 data/raw_pdf",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "pymupdf", "pypdf"),
        default="auto",
        help="PDF 读取后端，默认 auto（优先 pymupdf）",
    )
    parser.add_argument("--sample-first", type=int, default=SAMPLE_FIRST, help="前 N 页必抽，默认 10")
    parser.add_argument("--sample-extra", type=int, default=SAMPLE_EXTRA, help="中段补抽 N 页，默认 10")
    parser.add_argument("--json", default=None, help="把结果另存为 JSON（不覆盖已有文件）")
    parser.add_argument("--full-names", action="store_true", help="不截断文件名")
    parser.add_argument("--name-width", type=int, default=42, help="文件名显示宽度上限，默认 42")
    return parser.parse_args(argv)


def resolve_roots(raw_roots: list[str] | None) -> list[Path]:
    if not raw_roots:
        return list(DEFAULT_ROOTS)
    resolved: list[Path] = []
    for item in raw_roots:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = (PROJECT_ROOT / path).resolve()
        resolved.append(path)
    return resolved


def assign_labels(roots: list[Path]) -> list[tuple[str, Path]]:
    if len(roots) == 2 and roots == list(DEFAULT_ROOTS):
        return [("S", roots[0]), ("R", roots[1])]
    return [(f"R{index}", root) for index, root in enumerate(roots, 1)]


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    args = parse_args(argv)

    roots = resolve_roots(args.root)
    missing = [root for root in roots if not root.is_dir()]
    if missing:
        for root in missing:
            print(f"[FAIL] 目录不存在：{root}")
        return 2

    try:
        backend = pick_backend(args.backend)
    except RuntimeError as exc:
        print(f"[FAIL] {exc}")
        return 2

    labelled_roots = assign_labels(roots)

    print("# PDF 语料体检报告（只读扫描）\n")
    print(f"- 读取后端：`{backend.name}`")
    print(
        f"- 抽样策略：前 {args.sample_first} 页 + 中段均匀补抽 {args.sample_extra} 页（必含正中页）"
    )
    print(
        f"- 分类阈值：页均有效字符 >= {TEXT_OK_MIN:.0f} → text_ok；"
        f"{LOW_TEXT_MIN:.0f}~{TEXT_OK_MIN:.0f} → low_text_or_mixed；"
        f"< {LOW_TEXT_MIN:.0f} → scanned_ocr"
    )
    print("- 源图例：" + "；".join(f"`{label}` = `{root}`" for label, root in labelled_roots))

    found = [(label, root, iter_pdfs(root)) for label, root in labelled_roots]
    total = sum(len(pdfs) for _, _, pdfs in found)
    if total == 0:
        print("\n[FAIL] 指定目录下没有找到 PDF 文件。")
        return 2

    print(f"\n共发现 {total} 份 PDF，开始扫描…\n")
    reports: list[FileReport] = []
    for label, root, pdfs in found:
        for index, pdf in enumerate(pdfs, 1):
            report = triage_pdf(
                backend, pdf, root, label, args.sample_first, args.sample_extra
            )
            reports.append(report)
            print(
                f"  [{label}] {index}/{len(pdfs)} "
                f"{truncate_display(report.name, 48)} → {report.label}",
                flush=True,
            )

    fill_hashes(reports)

    ordered = sorted(reports, key=lambda r: (-r.size_bytes, r.name))

    section = 0

    def heading(title: str) -> None:
        nonlocal section
        section += 1
        print(f"\n## {section}. {title}\n")

    heading("逐文件汇总（按文件大小倒序）")
    print_detail_table(ordered, 0 if args.full_names else args.name_width)

    heading("分类统计（全量）")
    print_class_summary(ordered)

    heading("各来源目录概览")
    print_root_summary(ordered, labelled_roots)

    if len(labelled_roots) > 1:
        heading("目录对比")
        print_cross_comparison(ordered, labelled_roots)

    if any(r.garbled for r in ordered):
        heading("乱码明细（文本量可能达标，但字符本身不可信）")
        print_garble_detail(ordered)

    print_notes(ordered)

    elapsed = sum(r.elapsed_sec for r in ordered)
    print(f"\n扫描用时 {elapsed:.1f}s；本脚本未写入任何现有文件。")

    if args.json:
        out = Path(args.json)
        if not out.is_absolute():
            out = (PROJECT_ROOT / out).resolve()
        if out.exists():
            print(f"[SKIP] {out} 已存在，未覆盖。")
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "backend": backend.name,
                "roots": [{"label": label, "path": str(root)} for label, root in labelled_roots],
                "thresholds": {
                    "text_ok_min": TEXT_OK_MIN,
                    "low_text_min": LOW_TEXT_MIN,
                    "sample_first": args.sample_first,
                    "sample_extra": args.sample_extra,
                },
                "documents": [asdict(r) for r in ordered],
            }
            out.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"[OK] 结果已保存到 {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
