#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SteelRAG 上游准备工具：调用本地 MarkItDown 批量把 PDF 转成 UTF-8 Markdown。

重要：本文件位于 ``tools/``，不属于 ``steelrag`` 核心包。SteelRAG 的运行期
依赖中不包含任何 PDF 解析库，转换通过 subprocess 调用用户本机已安装的
MarkItDown（默认使用其项目内 .venv 的 markitdown.exe）。

用法：
    python tools/convert_pdfs_to_md.py
    python tools/convert_pdfs_to_md.py --force
    python tools/convert_pdfs_to_md.py --only 01 12
    python tools/convert_pdfs_to_md.py \\
        --pdf-dir data/raw_pdf/batch02_202611_steel20 \\
        --md-dir data/raw_md/batch02_202611_steel20

产出：
    data/raw_md/<同名>.md           合格文档
    data/quarantine_md/<同名>.md    字符数过少或大面积乱码的文档
    <md-dir>/_conversion_report.json  本次转换报告（默认落在输出目录内）
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw_pdf"
RAW_MD_DIR = PROJECT_ROOT / "data" / "raw_md"
QUARANTINE_DIR = PROJECT_ROOT / "data" / "quarantine_md"

_MARKITDOWN_DIR_ENV = os.getenv("MARKITDOWN_DIR", "").strip()
DEFAULT_MARKITDOWN_DIR = (
    Path(_MARKITDOWN_DIR_ENV).expanduser()
    if _MARKITDOWN_DIR_ENV
    else PROJECT_ROOT / ".markitdown"
)

MIN_CHARS = 500
MIN_CJK_RATIO_WARN = 0.02


@dataclass
class DocResult:
    source_pdf: str
    output_md: str
    status: str = "pending"  # converted / skipped / quarantined / failed
    chars: int = 0
    headings: int = 0
    table_rows: int = 0
    elapsed_sec: float = 0.0
    cjk_ratio: float = 0.0
    quarantine_reason: str = ""
    note: str = ""


@dataclass
class Report:
    markitdown: str
    started_at: str
    finished_at: str = ""
    total_sec: float = 0.0
    summary: dict = field(default_factory=dict)
    documents: list[dict] = field(default_factory=list)


def log(message: str) -> None:
    print(message, flush=True)


def find_markitdown(explicit: str | None) -> tuple[Path, Path]:
    """返回 (markitdown 可执行文件, MarkItDown 项目目录)。"""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_exe = os.getenv("MARKITDOWN_EXE", "").strip()
    if env_exe:
        candidates.append(Path(env_exe).expanduser())
    candidates.extend(
        [
            DEFAULT_MARKITDOWN_DIR / ".venv" / "Scripts" / "markitdown.exe",
            PROJECT_ROOT / ".venv" / "Scripts" / "markitdown.exe",
        ]
    )
    which = shutil.which("markitdown")
    if which:
        candidates.append(Path(which))

    for candidate in candidates:
        if candidate.is_file():
            # 若命中的是 MarkItDown 项目内的 .venv，则以其父目录作为工作目录，
            # 便于其读取同目录 config.json（OCR 等服务默认关闭）。
            project_dir = DEFAULT_MARKITDOWN_DIR
            try:
                if candidate.parent.name.lower() == "scripts" and candidate.parent.parent.name == ".venv":
                    project_dir = candidate.parent.parent.parent
            except Exception:
                pass
            return candidate.resolve(), project_dir

    raise FileNotFoundError(
        "未找到可执行的 markitdown。已检查：\n  - "
        + "\n  - ".join(str(c) for c in candidates)
        + "\n可通过 --markitdown 或环境变量 MARKITDOWN_EXE 指定 markitdown.exe。"
    )


def convert_one(
    exe: Path,
    project_dir: Path,
    pdf: Path,
    out_md: Path,
    timeout_sec: int,
) -> float:
    """调用外部 MarkItDown 转换单个 PDF，返回耗时秒数。"""
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = out_md.with_name(out_md.name + ".part")
    tmp_md.unlink(missing_ok=True)

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [str(exe), str(pdf), "-o", str(tmp_md)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            timeout=timeout_sec,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        tmp_md.unlink(missing_ok=True)
        raise RuntimeError(f"转换超时（>{timeout_sec}s）") from exc
    finally:
        elapsed = time.perf_counter() - started

    stdout = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    stderr = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        tmp_md.unlink(missing_ok=True)
        detail = (stderr or stdout or "无错误输出")[-1200:]
        raise RuntimeError(f"MarkItDown 退出码 {proc.returncode}: {detail}")
    if not tmp_md.exists() or tmp_md.stat().st_size == 0:
        tmp_md.unlink(missing_ok=True)
        detail = (stderr or stdout or "无输出")[-800:]
        raise RuntimeError(f"MarkItDown 未生成有效文件: {detail}")

    raw = tmp_md.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        tmp_md.unlink(missing_ok=True)
        raise RuntimeError(f"输出不是合法 UTF-8: {exc}") from exc
    # MarkItDown 会把 PDF 中的项目符号图标输出成 0x18；它不是乱码，
    # 只是一个占位控制符，统一替换成可见的圆点，避免误触发隔离。
    text = text.replace("\x18", "•")
    if not text.strip():
        tmp_md.unlink(missing_ok=True)
        raise RuntimeError("输出为空")

    # 把清洗后的文本写回临时文件，再原子替换为正式产物。
    tmp_md.write_text(text, encoding="utf-8", newline="")
    tmp_md.replace(out_md)
    if stdout:
        log(f"    [markitdown] {stdout[-300:]}")
    return elapsed


def inspect_markdown(text: str) -> tuple[int, int, int, float, list[str]]:
    """返回 (字符数, 标题数, 表格行数, 中文字符占比, 隔离原因列表)。"""
    chars = len(text)
    lines = text.splitlines()
    headings = sum(1 for line in lines if re.match(r"^#{1,6}\s+\S", line))
    table_rows = sum(
        1
        for line in lines
        if line.strip().startswith("|") and line.count("|") >= 2
    )
    total_nonspace = sum(1 for ch in text if not ch.isspace()) or 1
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    cjk_ratio = cjk / total_nonspace

    reasons: list[str] = []
    if chars < MIN_CHARS:
        reasons.append(f"字符数 {chars} < {MIN_CHARS}")

    replacement = text.count("\ufffd")
    if replacement >= 10 and replacement / max(chars, 1) > 0.001:
        reasons.append(f"UTF-8 替换符 {replacement} 个（{replacement / chars:.2%}）")

    if "锟斤拷" in text:
        reasons.append("检测到典型乱码串“锟斤拷”")

    bad_controls = sum(
        1
        for ch in text
        if ord(ch) < 32 and ch not in "\n\r\t\f"
    )
    # 仅当控制字符占比明显（>2%）才视为大面积不可读，避免把少量图标
    # 占位符误判成垃圾文档。
    if bad_controls >= 10 and bad_controls / max(chars, 1) > 0.02:
        reasons.append(f"异常控制字符 {bad_controls} 个（{bad_controls / chars:.2%}）")

    mojibake_hits = sum(text.count(token) for token in ("Ã", "Â", "â€", "ï¿½"))
    if mojibake_hits >= 30 and mojibake_hits / max(chars, 1) > 0.002:
        reasons.append(f"疑似西文乱码序列 {mojibake_hits} 处")

    return chars, headings, table_rows, cjk_ratio, reasons


def unique_destination(directory: Path, filename: str) -> Path:
    target = directory / filename
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    for index in range(2, 1000):
        candidate = directory / f"{stem}__{index}{suffix}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法为 {filename} 生成不冲突的隔离文件名")


def write_report(report: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def resolve_dir(raw: str | None, default: Path, label: str) -> Path:
    """把命令行目录解析为绝对路径；相对路径按项目根目录解析。"""
    if not raw:
        return default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if label == "PDF" and not path.is_dir():
        raise FileNotFoundError(f"PDF 目录不存在: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="批量调用本地 MarkItDown 将 PDF 转为 Markdown")
    parser.add_argument("--markitdown", default=None, help="markitdown.exe 路径")
    parser.add_argument("--force", action="store_true", help="已存在的 .md 也重新转换")
    parser.add_argument("--only", nargs="*", default=None, help="只处理文件名包含这些前缀的 PDF")
    parser.add_argument("--timeout", type=int, default=1800, help="单文件超时秒数，默认 1800")
    parser.add_argument("--pdf-dir", default=None,
                        help="PDF 源目录，默认 data/raw_pdf（相对路径按项目根解析）")
    parser.add_argument("--md-dir", default=None,
                        help="Markdown 输出目录，默认 data/raw_md；报告写入该目录")
    args = parser.parse_args()

    try:
        exe, project_dir = find_markitdown(args.markitdown)
    except FileNotFoundError as exc:
        log(f"[FAIL] {exc}")
        return 2

    try:
        pdf_dir = resolve_dir(args.pdf_dir, RAW_PDF_DIR, "PDF")
        md_dir = resolve_dir(args.md_dir, RAW_MD_DIR, "MD")
    except FileNotFoundError as exc:
        log(f"[FAIL] {exc}")
        return 2

    report_path = md_dir / "_conversion_report.json"

    if not pdf_dir.exists():
        log(f"[FAIL] 找不到 PDF 目录: {pdf_dir}")
        return 2

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if args.only:
        prefixes = tuple(args.only)
        pdfs = [p for p in pdfs if p.name.startswith(prefixes)]
    if not pdfs:
        log(f"[FAIL] {pdf_dir} 下没有匹配的 PDF")
        return 2

    md_dir.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 78)
    log("SteelRAG 上游转换：PDF -> Markdown（外部 MarkItDown，不污染核心依赖）")
    log("=" * 78)
    log(f"MarkItDown : {exe}")
    log(f"工作目录   : {project_dir}")
    log(f"PDF 目录   : {pdf_dir}")
    log(f"PDF 数量   : {len(pdfs)}")
    log(f"输出目录   : {md_dir}")
    log(f"隔离目录   : {QUARANTINE_DIR}")
    log("")

    report = Report(
        markitdown=str(exe),
        started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    overall_started = time.perf_counter()

    for index, pdf in enumerate(pdfs, 1):
        result = DocResult(source_pdf=pdf.name, output_md=f"{pdf.stem}.md")
        out_md = md_dir / result.output_md
        log(f"[{index:02d}/{len(pdfs)}] {pdf.name}")

        existing_text = ""
        if out_md.exists() and out_md.stat().st_size > 0 and not args.force:
            try:
                existing_text = out_md.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                existing_text = ""
            if existing_text.strip():
                chars, headings, table_rows, cjk_ratio, reasons = inspect_markdown(existing_text)
                result.status = "skipped"
                result.chars = chars
                result.headings = headings
                result.table_rows = table_rows
                result.cjk_ratio = cjk_ratio
                result.note = "已存在非空文件，断点跳过"
                if reasons:
                    dest = unique_destination(QUARANTINE_DIR, out_md.name)
                    shutil.move(str(out_md), str(dest))
                    result.status = "quarantined"
                    result.output_md = dest.name
                    result.quarantine_reason = "；".join(reasons)
                log(
                    f"    跳过（已存在，{chars} 字符 / {headings} 标题 / {table_rows} 表格行）"
                    + (" -> 已隔离" if result.status == "quarantined" else "")
                )
                report.documents.append(asdict(result))
                continue

        try:
            elapsed = convert_one(exe, project_dir, pdf, out_md, args.timeout)
            result.elapsed_sec = round(elapsed, 2)
            text = out_md.read_text(encoding="utf-8")
            chars, headings, table_rows, cjk_ratio, reasons = inspect_markdown(text)
            result.chars = chars
            result.headings = headings
            result.table_rows = table_rows
            result.cjk_ratio = round(cjk_ratio, 4)
            if reasons:
                dest = unique_destination(QUARANTINE_DIR, out_md.name)
                shutil.move(str(out_md), str(dest))
                result.status = "quarantined"
                result.output_md = dest.name
                result.quarantine_reason = "；".join(reasons)
                log(f"    隔离 -> {dest.name}: {result.quarantine_reason}")
            else:
                result.status = "converted"
                log(
                    f"    完成 {elapsed:.1f}s | {chars} 字符 | {headings} 标题 | "
                    f"{table_rows} 表格行"
                )
        except Exception as exc:
            out_md.unlink(missing_ok=True)
            result.status = "failed"
            result.note = f"{type(exc).__name__}: {exc}"
            log(f"    [FAIL] {result.note}")

        report.documents.append(asdict(result))

    report.total_sec = round(time.perf_counter() - overall_started, 2)
    report.finished_at = time.strftime("%Y-%m-%d %H:%M:%S")

    counts: dict[str, int] = {}
    for item in report.documents:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    ok_chars = sum(item["chars"] for item in report.documents if item["status"] in ("converted", "skipped"))
    report.summary = {
        "pdf_total": len(pdfs),
        "status_counts": counts,
        "qualified_chars": ok_chars,
        "total_sec": report.total_sec,
    }
    write_report(report, report_path)

    log("")
    log("=" * 108)
    log(
        f"{'#':>2}  {'文档':<44} {'字符数':>9} {'标题':>5} {'表格行':>6}  {'状态':<11} 备注"
    )
    log("-" * 108)
    for index, item in enumerate(report.documents, 1):
        name = item["output_md"]
        if len(name) > 44:
            name = name[:41] + "..."
        note = item["quarantine_reason"] or item["note"]
        if len(note) > 34:
            note = note[:31] + "..."
        log(
            f"{index:>2}  {name:<44} {item['chars']:>9,} {item['headings']:>5} "
            f"{item['table_rows']:>6}  {item['status']:<11} {note}"
        )
    log("-" * 108)
    log(f"汇总: {counts} | 合格文档总字符 {ok_chars:,} | 总耗时 {report.total_sec:.1f}s")
    log(f"报告: {report_path}")

    if counts.get("failed"):
        log("[WARN] 存在转换失败文件，请查看上表备注。")
        return 1
    log("[PASS] 转换与体检完成。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[FAIL] 用户中断", file=sys.stderr)
        raise SystemExit(130)
