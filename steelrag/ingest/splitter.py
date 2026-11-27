# -*- coding: utf-8 -*-
"""纯 Python Markdown 切分器（阶段二核心）。

设计目标
--------
1. 状态机区分普通文本、围栏代码块、Markdown 表格块；代码块内的 ``#``
   绝不会被当成标题。
2. 优先使用真实的 ``#``~``###`` 标题构建 heading_path；MarkItDown 0.1.7
   的 PDF 输出通常没有 Markdown 标题，因此自动降级识别中文伪标题
   （第X章/第X节、一、、（一）、4.2 等），再不行就段落聚合 + 滑窗兜底。
3. 表格尽量整块保留；超长表格只在行边界切分，并在每个子块重复表头行
   与分隔行（如适用），同时保留表前紧邻的“表N”标题。
4. text 存干净原文；embed_text 只给 bge-m3 加文档名/章节前缀。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable

from steelrag import config
from steelrag.types import Chunk, Document, Metadata, sanitize_metadata

_ATX_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_TABLE_SEPARATOR_RE = re.compile(r"^[|\-:\s]+$")
_TABLE_CAPTION_RE = re.compile(
    r"^(?:附?表|续表)\s*[0-9A-Za-z一二三四五六七八九十]+"
)
_CN_NUM = "一二三四五六七八九十百零〇"

_CHAPTER_RE = re.compile(rf"^第[{_CN_NUM}\d]+[章节篇]")
_CN_ENUM_RE = re.compile(rf"^[{_CN_NUM}]+、\s*\S")
_PAREN_ENUM_RE = re.compile(rf"^[（(][{_CN_NUM}]+[）)]\s*\S")
_NUM_HEADING_RE = re.compile(r"^(\d{1,2})(?:\.(\d{1,2}))?\s+(.+)$")
_ARABIC_ENUM_RE = re.compile(r"^(\d{1,2})、\s*(\S.{0,30})$")

_PAGE_NUMBER_RE = re.compile(r"^\d{1,3}$")


@dataclass
class _Block:
    kind: str  # text / table / code / heading / empty
    lines: list[str]
    start_line: int
    end_line: int
    heading_level: int = 0
    heading_title: str = ""
    caption_lines: list[str] = field(default_factory=list)
    caption_start_line: int = 0

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip("\n")


@dataclass
class _Section:
    heading_path: str
    level: int
    source: str  # heading_section / pseudo_heading_section / sliding_window
    blocks: list[_Block] = field(default_factory=list)


@dataclass
class _Draft:
    text: str
    start_line: int
    end_line: int
    chunk_type: str
    split_strategy: str
    heading_path: str


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def _is_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "-" not in stripped:
        return False
    return bool(_TABLE_SEPARATOR_RE.fullmatch(stripped)) and stripped.count("-") >= 3


def _is_fence(line: str) -> bool:
    return bool(_FENCE_RE.match(line))


def _pseudo_heading_level(line: str) -> int:
    """识别 MarkItDown 纯文本输出中的中文伪标题，返回 0 表示不是标题。"""

    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return 0
    if stripped.startswith("|") or _is_fence(stripped):
        return 0
    if stripped.startswith(("- ", "* ", "• ", "· ")):
        return 0

    if _CHAPTER_RE.match(stripped):
        return 1

    if _CN_ENUM_RE.match(stripped):
        return 2 if len(stripped) <= 80 else 0

    if _PAREN_ENUM_RE.match(stripped):
        return 3 if len(stripped) <= 90 else 0

    # 年度报告常见 "3、 公司主要会计数据和财务指标"；只接受很短的小标题，
    # 避免把 "1、 本年度报告摘要来自年度报告全文..." 这类正文误判为标题。
    arabic = _ARABIC_ENUM_RE.match(stripped)
    if arabic:
        title = arabic.group(2).strip()
        if (
            len(stripped) <= 26
            and not stripped.endswith(("。", "；", ";", "，", ",", "：", ":"))
            and "，" not in title
            and "。" not in title
        ):
            return 2

    # 只识别 "1 范围" / "4.2 力学性能" 这类 1~2 级编号标题；
    # 7.1.1 这种三级条款留给段落聚合，避免章节被切得过碎。
    numeric = _NUM_HEADING_RE.match(stripped)
    if numeric:
        title = numeric.group(3).strip()
        if not title:
            return 0
        if stripped.endswith(("，", ",", "；", ";", "：", ":")):
            return 0
        if stripped.endswith("。") and len(stripped) > 45:
            return 0
        # 排除 "1.5 倍"、"2.0 mm" 等数值型行：标题里通常不含纯单位开头。
        if re.match(r"^(mm|cm|m|kg|t|MPa|mm/s|%)\b", title, re.IGNORECASE):
            return 0
        return 1 if numeric.group(2) is None else 2

    return 0


def _count_atx_headings(lines: list[str]) -> int:
    count = 0
    in_fence = False
    fence_mark = ""
    for line in lines:
        stripped = line.strip()
        if not in_fence and _is_fence(stripped):
            in_fence = True
            fence_mark = stripped[:3]
            continue
        if in_fence:
            if stripped.startswith(fence_mark):
                in_fence = False
            continue
        if _ATX_RE.match(line):
            count += 1
    return count


def _mark_noise_lines(lines: list[str], heading_mode: str) -> list[str]:
    """把页码/重复页眉替换为空行，保留行号占位。

    MarkItDown 的 PDF 输出会夹带大量页眉与页码；它们对检索没有价值，
    还会打断段落。这里只处理非常保守的模式。
    """

    counts: dict[str, int] = {}
    for line in lines:
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("|")
            or _is_fence(stripped)
        ):
            continue
        counts[stripped] = counts.get(stripped, 0) + 1

    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if _PAGE_NUMBER_RE.match(stripped):
            cleaned.append("")
            continue
        if (
            stripped
            and not stripped.startswith("|")
            and not _is_fence(stripped)
            and counts.get(stripped, 0) >= 5
            and len(stripped) <= 60
            and not stripped.endswith(("。", "；", ";", "，", ","))
            and not _ATX_RE.match(line)
            and not _pseudo_heading_level(stripped)
        ):
            # 典型重复页眉：Q/BQB 306—2023、宝山钢铁股份有限公司2024年年度报告摘要
            cleaned.append("")
            continue
        cleaned.append(line)
    return cleaned


def _build_blocks(lines: list[str], use_atx: bool) -> list[_Block]:
    blocks: list[_Block] = []
    total = len(lines)
    index = 0

    while index < total:
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue

        # 1) 围栏代码块：内部 # 一律不是标题。
        fence_match = _FENCE_RE.match(lines[index])
        if fence_match:
            fence_mark = fence_match.group(1)[:3]
            start = index
            index += 1
            while index < total:
                if lines[index].strip().startswith(fence_mark):
                    index += 1
                    break
                index += 1
            blocks.append(
                _Block(
                    kind="code",
                    lines=lines[start:index],
                    start_line=start + 1,
                    end_line=index,
                )
            )
            continue

        # 2) Markdown 表格块：连续的 | 行整体收集。
        if _is_table_line(lines[index]):
            start = index
            while index < total and _is_table_line(lines[index]):
                index += 1
            table_lines = lines[start:index]
            if len(table_lines) >= 2 or table_lines[0].count("|") >= 3:
                blocks.append(
                    _Block(
                        kind="table",
                        lines=table_lines,
                        start_line=start + 1,
                        end_line=index,
                    )
                )
                continue
            # 单行且不像表格，退回普通文本处理。
            index = start

        # 3) 真实 Markdown 标题。
        atx = _ATX_RE.match(lines[index])
        if atx:
            title = atx.group(2).strip().rstrip("#").strip()
            blocks.append(
                _Block(
                    kind="heading",
                    lines=[lines[index]],
                    start_line=index + 1,
                    end_line=index + 1,
                    heading_level=len(atx.group(1)),
                    heading_title=title,
                )
            )
            index += 1
            continue

        # 4) 伪标题（仅在 Markdown 标题很少时启用）。
        if not use_atx:
            level = _pseudo_heading_level(lines[index])
            if level:
                blocks.append(
                    _Block(
                        kind="heading",
                        lines=[lines[index]],
                        start_line=index + 1,
                        end_line=index + 1,
                        heading_level=level,
                        heading_title=stripped,
                    )
                )
                index += 1
                continue

        # 5) 普通文本段：直到空行、表格、代码围栏或下一个标题。
        start = index
        index += 1
        while index < total:
            current = lines[index]
            current_stripped = current.strip()
            if not current_stripped:
                break
            if _is_fence(current):
                break
            if _is_table_line(current):
                break
            if _ATX_RE.match(current):
                break
            if not use_atx and _pseudo_heading_level(current):
                break
            index += 1
        blocks.append(
            _Block(
                kind="text",
                lines=lines[start:index],
                start_line=start + 1,
                end_line=index,
            )
        )

    return blocks


def _table_has_grade_row(block: _Block) -> bool:
    """表体是否已经出现 “BST700L / B320L / S550GD” 这类牌号数据行。"""

    for line in block.lines[1:]:
        if _is_table_separator(line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        for cell in cells:
            if re.match(r"^[A-Z]{1,6}\d", cell):
                return True
    return False


def _is_short_table_gap(block: _Block) -> bool:
    """判断两个表格块之间的文本是否只是表头碎片（如“本年比上年”“增减(%)”）。"""

    if block.kind != "text" or not block.lines or len(block.lines) > 3:
        return False
    for line in block.lines:
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) > 40:
            return False
        if stripped.endswith(("。", "；", ";", "，", ",")):
            return False
        if _TABLE_CAPTION_RE.match(stripped):
            return False
        if _ATX_RE.match(line) or _pseudo_heading_level(stripped):
            return False
    return True


def _merge_table_blocks(first: _Block, *rest: _Block) -> _Block:
    lines: list[str] = []
    for block in (first,) + rest:
        lines.extend(block.lines)
    return _Block(
        kind="table",
        lines=lines,
        start_line=first.start_line,
        end_line=rest[-1].end_line if rest else first.end_line,
    )


def _repair_table_blocks(blocks: list[_Block]) -> list[_Block]:
    """修复 MarkItDown 把一个表拆成多个块的问题。

    典型形态：
        | 单位：百万元 | ... |
        | --- | ... |
        本年比上年
        | | 2024年 | 2023年 | 2022年 |
        | --- | ... |
        增减(%)
        | 营业收入 | 322,115 | ... |

    只在“短表头碎片/空行”处合并，遇到“表N”标题、正文段落或脚注即停止，
    避免把真正独立的两张表粘在一起。
    """

    result: list[_Block] = []
    index = 0
    total = len(blocks)
    while index < total:
        block = blocks[index]
        if block.kind != "table":
            result.append(block)
            index += 1
            continue

        merged = block
        cursor = index + 1
        while cursor < total:
            candidate = blocks[cursor]
            if candidate.kind == "empty":
                cursor += 1
                continue

            if candidate.kind == "table":
                # 直接相邻：只有前一块尚未出现牌号数据行时才合并，
                # 防止把两张完整的独立数据表粘在一起。
                if _table_has_grade_row(merged):
                    break
                merged = _merge_table_blocks(merged, candidate)
                cursor += 1
                continue

            if _is_short_table_gap(candidate):
                lookahead = cursor + 1
                while lookahead < total and blocks[lookahead].kind == "empty":
                    lookahead += 1
                if lookahead < total and blocks[lookahead].kind == "table":
                    merged = _merge_table_blocks(merged, candidate, blocks[lookahead])
                    cursor = lookahead + 1
                    continue
            break

        result.append(merged)
        index = cursor

    return result


def _compose_heading_path(stack: list[tuple[int, str]]) -> str:
    if not stack:
        return ""
    titles = [title for _, title in stack]
    path = " > ".join(titles)
    if len(path) > 180 and len(titles) > 3:
        path = " > ".join(titles[-3:])
    return path


def _peel_table_captions(blocks: list[_Block]) -> list[_Block]:
    """把表格前紧邻的 “表N / 续表N” 标题从文本块移到表格块。"""

    result = [block for block in blocks if block.kind != "empty"]
    for index, block in enumerate(result):
        if block.kind != "table" or index == 0:
            continue
        previous = result[index - 1]
        if previous.kind != "text" or not previous.lines:
            continue

        search_from = max(0, len(previous.lines) - config.TABLE_CAPTION_MAX_LINES)
        for line_index in range(search_from, len(previous.lines)):
            candidate = previous.lines[line_index].strip()
            if not _TABLE_CAPTION_RE.match(candidate):
                continue
            tail = previous.lines[line_index:]
            if any(len(item.strip()) > 110 for item in tail):
                continue
            if any(item.strip().endswith("。") for item in tail):
                continue
            block.caption_lines = [item.strip() for item in tail if item.strip()]
            block.caption_start_line = previous.start_line + line_index
            previous.lines = previous.lines[:line_index]
            previous.end_line = (
                previous.start_line + len(previous.lines) - 1
                if previous.lines
                else previous.start_line - 1
            )
            if not previous.lines:
                previous.kind = "empty"
            break

    return [block for block in result if block.kind != "empty"]


def _split_by_sentences(text: str, max_chars: int, overlap: int) -> list[str]:
    """在句末标点处递归拆分超长文本，并保留小幅 overlap。"""

    if len(text) <= max_chars:
        return [text]

    # 保留标点；换行也作为天然边界。
    parts = re.findall(r"[^。！？；!?;\n]+[。！？；!?;]?|\n", text)
    if not parts:
        parts = [text]

    pieces: list[str] = []
    current = ""
    for part in parts:
        if len(part) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(part), max_chars):
                pieces.append(part[start : start + max_chars])
            continue
        if current and len(current) + len(part) > max_chars:
            pieces.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = tail + part
            if len(current) > max_chars:
                current = part
        else:
            current += part
    if current:
        pieces.append(current)
    return [piece.strip() for piece in pieces if piece.strip()]


def _split_long_line(
    text: str, line_no: int, max_chars: int, overlap: int
) -> list[tuple[int, int, str]]:
    pieces = _split_by_sentences(text, max_chars=max_chars, overlap=overlap)
    return [(line_no, line_no, piece) for piece in pieces]


def _chunk_text_blocks(
    blocks: list[_Block],
    heading_path: str,
    base_strategy: str,
    max_chars: int,
    overlap: int,
) -> list[_Draft]:
    """把同一章节下的若干文本块聚合/拆分到长度上限内。"""

    combined_length = sum(len(block.text) for block in blocks) + 2 * max(len(blocks) - 1, 0)
    if combined_length <= max_chars:
        text = "\n\n".join(block.text for block in blocks).strip()
        if not text:
            return []
        return [
            _Draft(
                text=text,
                start_line=blocks[0].start_line,
                end_line=blocks[-1].end_line,
                chunk_type="text",
                split_strategy=base_strategy,
                heading_path=heading_path,
            )
        ]

    # 行级聚合；单行超长时按句末标点递归拆分。
    units: list[tuple[int, str]] = []
    for block_index, block in enumerate(blocks):
        if block_index:
            units.append((block.start_line - 1, ""))
        for offset, line in enumerate(block.lines):
            units.append((block.start_line + offset, line.rstrip()))

    drafts: list[_Draft] = []
    current: list[str] = []
    current_start = 0
    current_end = 0
    current_len = 0
    hard_split_used = False

    def flush() -> None:
        nonlocal current, current_start, current_end, current_len
        text = "\n".join(current).strip()
        if text:
            drafts.append(
                _Draft(
                    text=text,
                    start_line=current_start,
                    end_line=current_end,
                    chunk_type="text",
                    split_strategy=(
                        "paragraph_split" if hard_split_used else base_strategy
                    ),
                    heading_path=heading_path,
                )
            )
        current = []
        current_len = 0
        current_start = 0
        current_end = 0

    for line_no, line in units:
        if not line:
            if current:
                current.append("")
                current_len += 1
            continue
        if len(line) > max_chars:
            flush()
            for piece_start, piece_end, piece in _split_long_line(
                line, line_no, max_chars, overlap
            ):
                drafts.append(
                    _Draft(
                        text=piece,
                        start_line=piece_start,
                        end_line=piece_end,
                        chunk_type="text",
                        split_strategy="paragraph_split",
                        heading_path=heading_path,
                    )
                )
            hard_split_used = True
            continue
        if current and current_len + len(line) + 1 > max_chars:
            flush()
        if not current:
            current_start = line_no
        current.append(line)
        current_len += len(line) + 1
        current_end = line_no

    flush()
    return drafts


def _table_drafts(
    block: _Block,
    heading_path: str,
    max_chars: int,
) -> list[_Draft]:
    """表格整块保留；超长时只在行边界切分并重复表头/分隔行。"""

    rows = [line for line in block.lines if line.strip()]
    if not rows:
        return []

    header = rows[0]
    separator = next((row for row in rows[1:] if _is_table_separator(row)), "")
    data_rows = [
        row
        for index, row in enumerate(rows)
        if index != 0 and not _is_table_separator(row)
    ]

    caption = list(block.caption_lines)
    prefix_lines = caption + [header]
    if separator:
        prefix_lines.append(separator)
    prefix = "\n".join(prefix_lines).strip("\n")
    start_line = block.caption_start_line or block.start_line

    def make_text(body: Iterable[str]) -> str:
        body_text = "\n".join(body).strip("\n")
        return (prefix + ("\n" + body_text if body_text else "")).strip()

    total_length = len(prefix) + sum(len(row) + 1 for row in data_rows)
    if total_length <= max_chars:
        return [
            _Draft(
                text=make_text(data_rows),
                start_line=start_line,
                end_line=block.end_line,
                chunk_type="table",
                split_strategy="table_whole",
                heading_path=heading_path,
            )
        ]

    drafts: list[_Draft] = []
    current_rows: list[str] = []
    current_length = len(prefix)

    def flush() -> None:
        nonlocal current_rows, current_length
        if not current_rows:
            return
        drafts.append(
            _Draft(
                text=make_text(current_rows),
                start_line=start_line,
                end_line=block.end_line,
                chunk_type="table",
                split_strategy="table_split",
                heading_path=heading_path,
            )
        )
        current_rows = []
        current_length = len(prefix)

    for row in data_rows:
        row_length = len(row) + 1
        if current_rows and current_length + row_length > max_chars:
            flush()
        if not current_rows and current_length + row_length > max_chars:
            # 极端异常：单行本身超过硬上限。保证不把超长文本送进 Embedding。
            available = max(max_chars - len(prefix) - 1, 200)
            for piece in _split_by_sentences(row, available, overlap=0):
                drafts.append(
                    _Draft(
                        text=make_text([piece]),
                        start_line=start_line,
                        end_line=block.end_line,
                        chunk_type="table",
                        split_strategy="table_row_oversize",
                        heading_path=heading_path,
                    )
                )
            continue
        current_rows.append(row)
        current_length += row_length

    flush()
    if not drafts:
        drafts.append(
            _Draft(
                text=make_text([]),
                start_line=start_line,
                end_line=block.end_line,
                chunk_type="table",
                split_strategy="table_whole",
                heading_path=heading_path,
            )
        )
    return drafts


def _code_drafts(
    block: _Block,
    heading_path: str,
    max_chars: int,
    overlap: int,
) -> list[_Draft]:
    text = block.text
    if len(text) <= max_chars:
        return [
            _Draft(
                text=text,
                start_line=block.start_line,
                end_line=block.end_line,
                chunk_type="code",
                split_strategy="code_whole",
                heading_path=heading_path,
            )
        ]

    drafts: list[_Draft] = []
    current: list[str] = []
    current_len = 0
    current_start = block.start_line
    current_end = block.start_line

    def flush() -> None:
        nonlocal current, current_len, current_start, current_end
        if not current:
            return
        drafts.append(
            _Draft(
                text="\n".join(current),
                start_line=current_start,
                end_line=current_end,
                chunk_type="code",
                split_strategy="code_split",
                heading_path=heading_path,
            )
        )
        current = []
        current_len = 0

    for offset, line in enumerate(block.lines):
        line_no = block.start_line + offset
        if len(line) > max_chars:
            flush()
            for piece in _split_by_sentences(line, max_chars, overlap):
                drafts.append(
                    _Draft(
                        text=piece,
                        start_line=line_no,
                        end_line=line_no,
                        chunk_type="code",
                        split_strategy="code_split",
                        heading_path=heading_path,
                    )
                )
            continue
        if current and current_len + len(line) + 1 > max_chars:
            flush()
        if not current:
            current_start = line_no
        current.append(line)
        current_len += len(line) + 1
        current_end = line_no

    flush()
    return drafts


def _merge_small_drafts(
    drafts: list[_Draft],
    min_chars: int,
    max_chars: int,
) -> list[_Draft]:
    """同一父标题内合并过短碎块；表格保持独立。"""

    merged: list[_Draft] = []
    for draft in drafts:
        if merged:
            previous = merged[-1]
            can_merge = (
                previous.chunk_type not in ("table", "code")
                and draft.chunk_type not in ("table", "code")
                and (
                    len(previous.text) < min_chars
                    or len(draft.text) < min_chars
                )
                and len(previous.text) + len(draft.text) + 2 <= max_chars
            )
            if can_merge:
                previous.text = previous.text + "\n\n" + draft.text
                previous.end_line = draft.end_line
                if previous.chunk_type != draft.chunk_type:
                    previous.chunk_type = "mixed"
                previous.split_strategy = "merged_small"
                continue
        merged.append(draft)
    return merged


def _merge_tiny_drafts(
    drafts: list[_Draft],
    *,
    tiny_chars: int = 30,
    max_chars: int,
) -> list[_Draft]:
    """跨章节兜底：把 30 字以下的脚注/页码残片并入相邻块。

    章节内 <100 字的合并由 _merge_small_drafts 完成；这里只处理仍然
    孤立的极小残片，避免 Chroma 中出现 2~9 字的噪声向量。
    """

    result: list[_Draft] = []
    for draft in drafts:
        if (
            result
            and draft.heading_path == result[-1].heading_path
            and len(draft.text) < tiny_chars
            and draft.chunk_type != "code"
            and result[-1].chunk_type != "code"
            and len(result[-1].text) + 2 + len(draft.text) <= max_chars
        ):
            previous = result[-1]
            previous.text = previous.text + "\n\n" + draft.text
            previous.end_line = draft.end_line
            if previous.chunk_type != draft.chunk_type:
                previous.chunk_type = "mixed"
            previous.split_strategy = "merged_small"
            continue
        result.append(draft)

    # 文档开头的极小残片向后并。
    if (
        len(result) >= 2
        and result[0].heading_path == result[1].heading_path
        and len(result[0].text) < tiny_chars
        and result[0].chunk_type != "code"
        and result[1].chunk_type != "code"
        and len(result[0].text) + 2 + len(result[1].text) <= max_chars
    ):
        first = result[0]
        second = result[1]
        second.text = first.text + "\n\n" + second.text
        second.start_line = min(first.start_line, second.start_line)
        if second.chunk_type != first.chunk_type:
            second.chunk_type = "mixed"
        second.split_strategy = "merged_small"
        result.pop(0)

    return result


def _section_drafts(
    section: _Section,
    max_chars: int,
    target_chars: int,
    min_chars: int,
    overlap: int,
) -> list[_Draft]:
    blocks = _peel_table_captions(section.blocks)
    if not blocks:
        return []

    drafts: list[_Draft] = []
    text_buffer: list[_Block] = []
    text_size = 0

    def flush_text() -> None:
        nonlocal text_buffer, text_size
        if not text_buffer:
            return
        drafts.extend(
            _chunk_text_blocks(
                text_buffer,
                heading_path=section.heading_path,
                base_strategy=section.source,
                max_chars=max_chars,
                overlap=overlap,
            )
        )
        text_buffer = []
        text_size = 0

    for block in blocks:
        if block.kind == "table":
            intro_text = ""
            intro_start = 0
            if text_buffer and text_size < min_chars:
                intro_text = "\n\n".join(item.text for item in text_buffer).strip()
                intro_start = text_buffer[0].start_line
                text_buffer = []
                text_size = 0
            else:
                flush_text()

            table_chunks = _table_drafts(block, section.heading_path, max_chars)
            if intro_text and table_chunks:
                if len(intro_text) + 2 + len(table_chunks[0].text) <= max_chars:
                    table_chunks[0].text = intro_text + "\n\n" + table_chunks[0].text
                    table_chunks[0].start_line = min(intro_start, table_chunks[0].start_line)
                    table_chunks[0].chunk_type = "mixed"
                else:
                    # 表块已接近硬上限时，宁可让 intro 独立成块，也不能突破 3000 字符。
                    drafts.append(
                        _Draft(
                            text=intro_text,
                            start_line=intro_start,
                            end_line=intro_start,
                            chunk_type="text",
                            split_strategy=section.source,
                            heading_path=section.heading_path,
                        )
                    )
            drafts.extend(table_chunks)
            continue

        if block.kind == "code":
            flush_text()
            drafts.extend(
                _code_drafts(block, section.heading_path, max_chars, overlap)
            )
            continue

        # 普通文本：先按目标长度聚合，遇到硬上限立即落块。
        if text_buffer and text_size + len(block.text) + 2 > max_chars:
            flush_text()
        text_buffer.append(block)
        text_size += len(block.text) + 2
        if text_size >= target_chars:
            flush_text()

    flush_text()
    return _merge_small_drafts(drafts, min_chars, max_chars)


def split_document(
    document: Document,
    *,
    max_chars: int | None = None,
    target_chars: int | None = None,
    min_chars: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """把一份 Document 切分为 Chunk 列表。"""

    max_chars = max_chars or config.CHUNK_MAX_CHARS
    target_chars = target_chars or config.CHUNK_TARGET_CHARS
    min_chars = min_chars or config.CHUNK_MIN_CHARS
    overlap = config.CHUNK_OVERLAP_CHARS if overlap is None else overlap

    text = document.text.replace("\r\n", "\n").replace("\r", "\n")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.split("\n")

    atx_count = _count_atx_headings(lines)
    use_atx = atx_count >= 3
    lines = _mark_noise_lines(lines, "atx" if use_atx else "pseudo")
    blocks = _build_blocks(lines, use_atx=use_atx)
    blocks = _repair_table_blocks(blocks)

    heading_blocks = [block for block in blocks if block.kind == "heading"]
    has_any_heading = bool(heading_blocks)

    # 构建章节：标题栈负责 heading_path，普通块挂到当前章节下。
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(
        heading_path="",
        level=0,
        source="sliding_window" if not has_any_heading else "heading_section",
    )

    for block in blocks:
        if block.kind == "heading":
            level = block.heading_level
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.heading_title))
            source = "heading_section" if _ATX_RE.match(block.lines[0]) else "pseudo_heading_section"
            current = _Section(
                heading_path=_compose_heading_path(stack),
                level=level,
                source=source,
            )
            sections.append(current)
            continue

        if not sections:
            sections.append(current)
        current.blocks.append(block)

    if not sections:
        sections.append(current)
    if not has_any_heading:
        # 无任何标题：整篇作为一个滑窗章节。
        sections = [
            _Section(
                heading_path="",
                level=0,
                source="sliding_window",
                blocks=[block for block in blocks if block.kind != "heading"],
            )
        ]

    all_drafts: list[_Draft] = []
    for section in sections:
        all_drafts.extend(
            _section_drafts(
                section,
                max_chars=max_chars,
                target_chars=target_chars,
                min_chars=min_chars,
                overlap=overlap,
            )
        )
    all_drafts = _merge_tiny_drafts(all_drafts, max_chars=max_chars)

    chunks: list[Chunk] = []
    for index, draft in enumerate(all_drafts, 1):
        clean_text = draft.text.strip()
        if not clean_text:
            continue
        heading_path = draft.heading_path.strip()
        prefix_heading = heading_path or "（无标题）"
        embed_text = f"[{document.doc_name} | {prefix_heading}]\n{clean_text}"

        metadata: Metadata = dict(document.metadata)
        metadata.update(
            {
                "doc_name": document.doc_name,
                "source_file": document.source_file,
                "heading_path": heading_path,
                "chunk_type": draft.chunk_type,
                "split_strategy": draft.split_strategy,
                "start_line": int(draft.start_line),
                "end_line": int(draft.end_line),
                "char_count": len(clean_text),
                "chunk_index": index,
            }
        )
        chunk_id = (
            f"{document.doc_name}::"
            f"{hashlib.sha1(clean_text.encode('utf-8')).hexdigest()[:10]}::{index:05d}"
        )
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc_name=document.doc_name,
                source_file=document.source_file,
                text=clean_text,
                embed_text=embed_text,
                heading_path=heading_path,
                start_line=int(draft.start_line),
                end_line=int(draft.end_line),
                chunk_type=draft.chunk_type,
                split_strategy=draft.split_strategy,
                metadata=sanitize_metadata(metadata),
            )
        )
    return chunks


def summarize_chunks(chunks: list[Chunk]) -> dict[str, object]:
    """建库前统计：总块数、长度、策略/类型分布、文档排名。"""

    total = len(chunks)
    if not total:
        return {
            "total_chunks": 0,
            "documents": 0,
            "avg_chars": 0,
            "max_chars": 0,
            "min_chars": 0,
            "strategy_counts": {},
            "type_counts": {},
            "per_doc_counts": [],
        }

    lengths = [len(chunk.text) for chunk in chunks]
    strategy_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    per_doc: dict[str, int] = {}
    for chunk in chunks:
        strategy_counts[chunk.split_strategy] = (
            strategy_counts.get(chunk.split_strategy, 0) + 1
        )
        type_counts[chunk.chunk_type] = type_counts.get(chunk.chunk_type, 0) + 1
        per_doc[chunk.doc_name] = per_doc.get(chunk.doc_name, 0) + 1

    return {
        "total_chunks": total,
        "documents": len(per_doc),
        "avg_chars": round(sum(lengths) / total, 1),
        "max_chars": max(lengths),
        "min_chars": min(lengths),
        "strategy_counts": dict(
            sorted(strategy_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "type_counts": dict(
            sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))
        ),
        "per_doc_counts": sorted(per_doc.items(), key=lambda item: -item[1]),
    }
