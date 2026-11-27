#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""batch02 语料 Markdown 预处理（幂等，只读 raw，写到 clean）。

设计原则
--------
1. 只位于 tools/，不 import steelrag，不触碰核心包与运行期依赖。
2. 幂等：同一份输入重复清洗结果完全一致；--verify 会在内存里再跑一遍比对。
3. 对「已规范」文档零副作用：ATX 标题 >= 10 的文档（视觉模型转出的 6 份）
   原样复制，不参与任何改写。
4. 规则只处理可验证的脏排版，不做语义改写。

用法：
    python tools/preprocess_md.py
    python tools/preprocess_md.py --src data/raw_md/batch02_202611_steel20 \
        --dst data/clean_md/batch02_202611_steel20
    python tools/preprocess_md.py --diff-count 2 --verify
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = PROJECT_ROOT / "data" / "raw_md" / "batch02_202611_steel20"
DEFAULT_DST = PROJECT_ROOT / "data" / "clean_md" / "batch02_202611_steel20"

CLEAN_ATX_THRESHOLD = 10  # 达到该标题数的文档视为已规范，原样复制

CID_RE = re.compile(r"\s*\(cid:\d+\)")
ATX_RE = re.compile(r"^(#{1,6})\s+\S")
DOT_LEADER_RE = re.compile(r"^.{0,110}(?:\.{4,}|…{2,})\s*(?:[-–—]\s*)?\d*\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")

CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+[章篇]\s*\S")
SECTION_RE = re.compile(r"^第[一二三四五六七八九十百零〇\d]+节\s*\S")
NUM3_RE = re.compile(r"^\d{1,2}\.\d{1,2}\.\d{1,2}\s*\S")
NUM2_RE = re.compile(r"^\d{1,2}\.\d{1,2}\s*[^\d.\s]")
NUM2_TIGHT_RE = re.compile(r"^\d{1,2}\.\d{1,2}(?=[\u4e00-\u9fff])")
NUM1_RE = re.compile(r"^\d{1,2}\s+[^\d.\s]")
PAREN_RE = re.compile(r"^[（(]\d{1,2}[)）][.、]?\s*[^\d\s]")
UNIT_LINE_RE = re.compile(
    r"^\d+(?:\.\d+)*\s*(?:mm|cm|m|kg|t|MPa|kPa|%|℃|°C|s|min|h|kN|N|r/min)\b",
    re.IGNORECASE,
)
UNIT_ROW_RE = re.compile(r"^(?:单位|币种)\s*[:：]")

# 力学符号断行：R + 换行 + 后缀
SYMBOL_SUFFIXES = {"p0.2", "p1.0", "p0.01", "eL", "eH", "m", "A", "c", "s", "k", "t"}
ROMAN_JUNK_RE = re.compile(r"^[\divxlcdmIVXLCDM.、,，()（）\-–—/]+$")


@dataclass
class FileStats:
    name: str
    chars_before: int = 0
    chars_after: int = 0
    headings_added: int = 0
    tables_total: int = 0
    tables_changed: int = 0
    noise_removed: int = 0
    bypassed: bool = False
    idempotent: bool = True
    diffs: list[tuple[str, str]] = field(default_factory=list)


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------


def is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


def split_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def is_separator(cells: list[str]) -> bool:
    if not cells:
        return False
    for cell in cells:
        if not cell:
            continue
        if not re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")):
            return False
    return any(cell for cell in cells)


def build_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def build_separator(count: int) -> str:
    return "| " + " | ".join("---" for _ in range(count)) + " |"


def count_atx(text: str) -> int:
    return sum(1 for line in text.splitlines() if ATX_RE.match(line))


# --------------------------------------------------------------------------
# 噪声清理
# --------------------------------------------------------------------------


def join_split_symbols(lines: list[str]) -> tuple[list[str], int]:
    """把 'R' 与下一行 'p0.2/eL/m' 合并成 Rp0.2 / ReL / Rm。"""
    out: list[str] = []
    joined = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if stripped == "R" and index + 1 < len(lines):
            nxt = lines[index + 1].strip()
            if nxt in SYMBOL_SUFFIXES:
                out.append("R" + nxt)
                joined += 1
                index += 2
                continue
        out.append(line)
        index += 1
    return out, joined


def is_junk_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 4:
        return False
    if stripped.startswith(("#", "|", "-", "*", ">", "```")):
        return False
    if ROMAN_JUNK_RE.fullmatch(stripped):
        return True
    cjk = re.findall(r"[\u4e00-\u9fff]", stripped)
    latin = re.findall(r"[A-Za-z]", stripped)
    return len(cjk) <= 1 and len(latin) <= 1


def drop_noise(lines: list[str]) -> tuple[list[str], int]:
    """删除 (cid) 残留、目录点线、连续 >=3 行的图表坐标轴碎行。"""
    removed = 0
    cleaned: list[str] = []
    for line in lines:
        new_line = CID_RE.sub("", line)
        if new_line != line:
            removed += 1
        cleaned.append(new_line)

    # 目录点线：只删除非表格行
    no_toc: list[str] = []
    for line in cleaned:
        if not is_table_line(line) and DOT_LEADER_RE.match(line.strip()):
            removed += 1
            continue
        no_toc.append(line)

    # 连续短碎行
    result: list[str] = []
    index = 0
    while index < len(no_toc):
        if is_junk_line(no_toc[index]):
            end = index
            while end < len(no_toc) and is_junk_line(no_toc[end]):
                end += 1
            run = no_toc[index:end]
            if end - index >= 3:
                removed += len(run)
                index = end
                continue
        result.append(no_toc[index])
        index += 1
    return result, removed


# --------------------------------------------------------------------------
# 表格清洗
# --------------------------------------------------------------------------


def merge_header_rows(rows: list[list[str]]) -> list[str]:
    width = max((len(row) for row in rows), default=0)
    merged = [""] * width
    for row in rows:
        for col in range(width):
            cell = row[col] if col < len(row) else ""
            if not cell:
                continue
            if cell not in merged[col].split(" / "):
                merged[col] = f"{merged[col]} / {cell}".strip(" /")
    return merged


def clean_table(rows: list[list[str]]) -> tuple[list[list[str]], str, bool]:
    """返回 (新行, 抽出的说明行, 是否有改动)。"""
    if not rows:
        return rows, "", False

    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]

    sep_index = next((i for i, row in enumerate(normalized) if is_separator(row)), -1)
    header_part = normalized[:sep_index] if sep_index > 0 else []
    body_part = normalized[sep_index + 1 :] if sep_index >= 0 else normalized

    caption = ""
    if header_part and UNIT_ROW_RE.match("".join(header_part[0])):
        caption = " ".join(cell for cell in header_part.pop(0) if cell)
    while header_part and not any(header_part[0]):
        header_part.pop(0)
    if len(header_part) > 1:
        header_part = [merge_header_rows(header_part)]

    combined = header_part + body_part
    if combined:
        keep = [col for col in range(width) if any(row[col] for row in combined)]
        if not keep:
            keep = [0]
        combined = [[row[col] for col in keep] for row in combined]
        if sep_index >= 0:
            combined = [combined[0], ["---"] * len(keep)] + combined[1:]

    changed = bool(caption) or combined != normalized
    return combined, caption, changed


def clean_tables(lines: list[str]) -> tuple[list[str], int, int, list[tuple[int, str, str]]]:
    """返回 (新行, 表格数, 改动数, diff 片段)。"""
    out: list[str] = []
    total = 0
    changed = 0
    diffs: list[tuple[int, str, str]] = []
    index = 0
    while index < len(lines):
        if not is_table_line(lines[index]):
            out.append(lines[index])
            index += 1
            continue

        end = index
        block: list[str] = []
        while end < len(lines) and is_table_line(lines[end]):
            block.append(lines[end])
            end += 1

        total += 1
        rows = [split_row(line) for line in block]
        new_rows, caption, dirty = clean_table(rows)
        if not dirty:
            out.extend(block)
            index = end
            continue

        new_block = [build_row(row) for row in new_rows]
        changed += 1
        if len(diffs) < 50:
            before = "\n".join(block[:8])
            after_lines = ([caption, ""] if caption else []) + new_block[:8]
            score = min(len(rows), 20) + min(max(len(row) for row in rows), 10)
            diffs.append((score, before, "\n".join(after_lines)))
        if caption:
            out.append(caption)
            out.append("")
        out.extend(new_block)
        index = end
    return out, total, changed, diffs


# --------------------------------------------------------------------------
# 标题提升
# --------------------------------------------------------------------------


def heading_level(line: str) -> int:
    stripped = line.strip()
    if not stripped or len(stripped) > 70:
        return 0
    if stripped.startswith(("#", "|", "-", "*", ">", "```")):
        return 0
    if DOT_LEADER_RE.match(stripped):
        return 0
    if stripped.endswith(("。", "；", ";", "，", ",", "：", ":")):
        return 0
    if UNIT_LINE_RE.match(stripped):
        return 0

    if CHAPTER_RE.match(stripped):
        return 1
    if SECTION_RE.match(stripped):
        return 2
    if NUM3_RE.match(stripped):
        return 3
    if NUM2_RE.match(stripped) or NUM2_TIGHT_RE.match(stripped):
        return 2
    if NUM1_RE.match(stripped):
        number = int(re.match(r"^(\d{1,2})", stripped).group(1))
        return 1 if number <= 20 else 0
    if PAREN_RE.match(stripped):
        return 3
    return 0


def _next_is_heading(lines: list[str], start: int) -> bool:
    for index in range(start + 1, min(start + 5, len(lines))):
        stripped = lines[index].strip()
        if not stripped:
            continue
        return bool(ATX_RE.match(stripped) or heading_level(stripped))
    return False


def promote_headings(lines: list[str]) -> tuple[list[str], int]:
    if count_atx("\n".join(lines)) >= CLEAN_ATX_THRESHOLD:
        return lines, 0

    out: list[str] = []
    added = 0
    in_fence = False
    for index, line in enumerate(lines):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence or is_table_line(line):
            out.append(line)
            continue
        level = heading_level(line)
        # 目录页里章节行会连续出现；下一行仍是章节候选时判定为目录，不提升，
        # 避免制造大量只有标题、没有正文的空章节。
        if level and _next_is_heading(lines, index):
            out.append(line)
            continue
        if level:
            out.append("#" * level + " " + line.strip())
            added += 1
        else:
            out.append(line)
    return out, added


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def clean_text(text: str) -> tuple[str, dict[str, int], list[tuple[str, str]]]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines, joined = join_split_symbols(lines)
    lines, noise = drop_noise(lines)
    lines, tables, tables_changed, diffs = clean_tables(lines)
    lines, headings = promote_headings(lines)

    result = "\n".join(lines).strip() + "\n"
    stats = {
        "noise_removed": noise + joined,
        "tables_total": tables,
        "tables_changed": tables_changed,
        "headings_added": headings,
    }
    return result, stats, diffs


def run(src: Path, dst: Path, diff_count: int, verify: bool) -> int:
    if not src.is_dir():
        print(f"[FAIL] 源目录不存在: {src}")
        return 2

    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.glob("*.md") if not p.name.startswith("_"))
    if not files:
        print(f"[FAIL] {src} 下没有 .md")
        return 2

    all_stats: list[FileStats] = []
    diff_pool: list[tuple[int, str, str, str]] = []

    for path in files:
        text = path.read_text(encoding="utf-8")
        stats = FileStats(name=path.name, chars_before=len(text))
        if count_atx(text) >= CLEAN_ATX_THRESHOLD:
            # 已规范文档按字节复制，保证零副作用（含原始换行符）
            shutil.copy2(path, dst / path.name)
            stats.bypassed = True
            stats.chars_after = len(text)
            all_stats.append(stats)
            continue

        cleaned, info, diffs = clean_text(text)
        stats.noise_removed = info["noise_removed"]
        stats.tables_total = info["tables_total"]
        stats.tables_changed = info["tables_changed"]
        stats.headings_added = info["headings_added"]
        if verify:
            again, _, _ = clean_text(cleaned)
            stats.idempotent = again == cleaned
        for score, before, after in diffs[:3]:
            bonus = 4 if path.name.startswith(("GB_T", "GB4")) else 0
            diff_pool.append((score + bonus, path.name, before, after))
        stats.chars_after = len(cleaned)
        (dst / path.name).write_text(cleaned, encoding="utf-8", newline="\n")
        all_stats.append(stats)

    print("\n## 1. 清洗统计\n")
    print("| 文件 | 字符(前) | 字符(后) | 标题+ | 表格(改/总) | 噪声行 | 状态 |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for s in all_stats:
        state = "原样复制" if s.bypassed else ("幂等" if s.idempotent else "**非幂等**")
        print(
            f"| {s.name[:44]} | {s.chars_before:,} | {s.chars_after:,} | "
            f"{s.headings_added} | {s.tables_changed}/{s.tables_total} | "
            f"{s.noise_removed} | {state} |"
        )

    total_before = sum(s.chars_before for s in all_stats)
    total_after = sum(s.chars_after for s in all_stats)
    print(
        f"\n合计：{len(all_stats)} 份 | {total_before:,} → {total_after:,} 字符 "
        f"({(total_after - total_before) / total_before:+.1%}) | "
        f"标题 +{sum(s.headings_added for s in all_stats)} | "
        f"表格改动 {sum(s.tables_changed for s in all_stats)}"
    )
    bad = [s.name for s in all_stats if not s.idempotent]
    if bad:
        print(f"[WARN] 非幂等文件: {bad}")

    if diff_pool:
        diff_pool.sort(key=lambda item: (-item[0], item[1]))
        print(f"\n## 2. 表格 Diff 抽检（{min(diff_count, len(diff_pool))} 处）\n")
        for _, name, before, after in diff_pool[:diff_count]:
            print(f"### {name}\n")
            print("清洗前：\n\n```markdown")
            print(before[:900])
            print("```\n\n清洗后：\n\n```markdown")
            print(after[:900])
            print("```\n")

    return 0 if not bad else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="batch02 Markdown 清洗（幂等）")
    parser.add_argument("--src", default=str(DEFAULT_SRC), help="原始 md 目录")
    parser.add_argument("--dst", default=str(DEFAULT_DST), help="清洗输出目录")
    parser.add_argument("--diff-count", type=int, default=2, help="展示几处表格 diff")
    parser.add_argument("--verify", action="store_true", default=True, help="内存复跑验证幂等")
    args = parser.parse_args(argv)

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.is_absolute():
        src = (PROJECT_ROOT / src).resolve()
    if not dst.is_absolute():
        dst = (PROJECT_ROOT / dst).resolve()

    return run(src, dst, args.diff_count, args.verify)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    raise SystemExit(main())
