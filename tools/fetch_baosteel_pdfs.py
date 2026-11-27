#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SteelRAG 辅助脚本：批量下载宝钢公开 PDF 语料。

与 RAG 核心完全隔离：
- 只写入 data/raw_pdf/，不触碰 data/raw_md/*.md 的只读输入边界；
- 只使用 Python 标准库，不引入 requirements.txt 之外的依赖；
- 不做 PDF 转 Markdown / OCR，转换属于后续阶段。

用法：
    python tools/fetch_baosteel_pdfs.py                 # 仅下载 13 份必下清单
    python tools/fetch_baosteel_pdfs.py --crawl-portal  # 追加抓取官网产品手册（最多 15 份）

退出码：
    0 = 必下清单全部成功（含此前已下载）
    1 = 存在失败项
"""

from __future__ import annotations

import argparse
import re
import socket
import ssl
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw_pdf"

MIN_PDF_BYTES = 10 * 1024
PDF_MAGIC = b"%PDF-"
CHUNK = 64 * 1024
MAX_RETRIES = 2
DEFAULT_TIMEOUT = 60.0
BACKOFF_SECONDS = (2.0, 4.0)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

PORTAL_URL = "https://esales.baosteel.com/baosteel_bsi/sso/cp_cpscxz.jsp"
PORTAL_BASE = "https://esales.baosteel.com/"
MAX_EXTRA_MANUALS = 15

# 阶段三/四“库外拒答测试”的刻意知识盲区：命中即跳过。
BLOCK_KEYWORDS = ("管线钢", "不锈钢")

# 站点 -> Referer。宝钢/巨潮/雪球对缺失 Referer 的请求较敏感。
REFERER_MAP = {
    "esales.baosteel.com": "https://esales.baosteel.com/",
    "ecommerce.ibaosteel.com": "https://ecommerce.ibaosteel.com/",
    "metalworld.ustb.edu.cn": "https://metalworld.ustb.edu.cn/",
    "i7.antpedia.com": "https://www.antpedia.com/",
    "www.mee.gov.cn": "https://www.mee.gov.cn/",
    "stockn.xueqiu.com": "https://xueqiu.com/",
    "stockmc.xueqiu.com": "https://xueqiu.com/",
    "static.cninfo.com.cn": "http://www.cninfo.com.cn/",
}

# 13 份已验证直链（文件名, URL）
MANDATORY: list[tuple[str, str]] = [
    ("01_QBQB306-2023_汽车大梁热连轧.pdf",
     "http://ecommerce.ibaosteel.com/baosteel/manufacturerStandard/pdf2023/QBQB306-2023.pdf"),
    ("02_QBQB420-2014_热镀锌镀层钢板.pdf",
     "https://esales.baosteel.com/baosteel/standard2003/pdf2016/BQB420-2014.pdf"),
    ("03_QBQB408-2014_冷成形冷轧低碳钢.pdf",
     "https://esales.baosteel.com/baosteel/standard2003/pdf2016/BQB408-2014.pdf"),
    ("04_宝钢热冲压钢_PHS1810C.pdf",
     "http://esales.baosteel.com/portal/download/manual/PHS.pdf"),
    ("05_宝钢_酸洗钢夹渣缺陷分析与控制.pdf",
     "https://metalworld.ustb.edu.cn/cn/article/pdf/preview/JSSJ201804013.pdf"),
    ("06_宝钢_汽车用冷轧钢板产品手册.pdf",
     "http://esales.baosteel.com/portal/download/manual/ColdRolled-Automotive.pdf"),
    ("07_宝钢特钢_Mn13高锰耐磨钢板手册.pdf",
     "https://esales.baosteel.com/bsi/ologin/pdf/cpscxz/cpscxz1617.pdf"),
    ("08_GBT226-2015_钢的低倍组织及缺陷酸蚀检验法.pdf",
     "https://i7.antpedia.com/standard/files/pdfs_ora/CN-GB/cbd/GB_T%20226-2015_2701.pdf"),
    ("09_生态环境部_钢铁炼钢污染防治最佳可行技术导则.pdf",
     "https://www.mee.gov.cn/gkml/hbb/bgth/200911/W020091109530061327333.pdf"),
    ("10_宝钢股份_2024可持续发展报告ESG.pdf",
     "https://stockn.xueqiu.com/SH600019/20250425463373.pdf"),
    ("11_宝钢股份_2025可持续发展报告ESG.pdf",
     "https://stockmc.xueqiu.com/202604/600019_20260430_7XWZ.pdf"),
    ("12_宝钢股份_2024年年度报告摘要.pdf",
     "http://static.cninfo.com.cn/finalpage/2025-04-26/1223329105.PDF"),
    ("13_宝钢股份_2025年年度报告摘要.pdf",
     "http://static.cninfo.com.cn/finalpage/2026-04-30/1225257464.PDF"),
]

_WARNED_SSL_HOSTS: set[str] = set()


# --------------------------------------------------------------------------
# 输出排版（按东亚字符宽度对齐，避免中文表格错位）
# --------------------------------------------------------------------------
def _char_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def text_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def pad(text: str, width: int) -> str:
    return text + " " * max(0, width - text_width(text))


def mb(size: int) -> str:
    return f"{size / (1024 * 1024):.2f}"


# --------------------------------------------------------------------------
# HTTP 基础
# --------------------------------------------------------------------------
def referer_for(url: str) -> str:
    host = urllib.parse.urlsplit(url).hostname or ""
    return REFERER_MAP.get(host, f"{urllib.parse.urlsplit(url).scheme}://{host}/")


def build_headers(url: str) -> dict[str, str]:
    return {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,application/octet-stream,text/html;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Referer": referer_for(url),
        "Connection": "close",
    }


def _is_cert_error(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, ssl.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(exc):
        return True
    if isinstance(exc, urllib.error.URLError):
        return _is_cert_error(exc.reason) if isinstance(exc.reason, BaseException) else False
    return False


def fetch(url: str, *, timeout: float, sink=None) -> tuple[int, dict[str, str], int]:
    """GET 下载，返回 (状态码, 响应头, 字节数)。

    esales.baosteel.com 的证书与主机名不匹配（证书链问题）。首次用系统校验证书，
    遇到证书错误时回退到不校验证书，并打印一次警告——仅用于下载公开技术文档。
    """
    contexts = [("verified", ssl.create_default_context())]
    contexts.append(("insecure", ssl._create_unverified_context()))

    last_exc: BaseException | None = None
    for label, ctx in contexts:
        req = urllib.request.Request(url, headers=build_headers(url))
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                total = 0
                while True:
                    chunk = resp.read(CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if sink is not None:
                        sink(chunk)
                if label == "insecure":
                    host = urllib.parse.urlsplit(url).hostname or url
                    if host not in _WARNED_SSL_HOSTS:
                        _WARNED_SSL_HOSTS.add(host)
                        print(f"  [WARN] {host} 证书校验失败，已回退不校验 TLS（公开文档下载）")
                return resp.status, headers, total
        except urllib.error.HTTPError:
            raise
        except Exception as exc:  # noqa: BLE001 - 需要区分证书错误与其他网络错误
            if label == "verified" and _is_cert_error(exc):
                last_exc = exc
                continue
            raise
    raise last_exc if last_exc else RuntimeError("未知网络错误")


def fetch_text(url: str, *, timeout: float) -> tuple[str, dict[str, str]]:
    """抓取 HTML 页面，按 charset/GB18030 解码。"""
    buffer = bytearray()

    def sink(chunk: bytes) -> None:
        buffer.extend(chunk)

    status, headers, _ = fetch(url, timeout=timeout, sink=sink)
    raw = bytes(buffer)
    charset = ""
    match = re.search(r"charset=([\w-]+)", headers.get("content-type", ""), re.I)
    if match:
        charset = match.group(1)
    if not charset:
        head = raw[:4096].decode("ascii", "ignore")
        match = re.search(r'charset=["\']?([\w-]+)', head, re.I)
        if match:
            charset = match.group(1)
    candidates = [charset, "utf-8", "gb18030"] if charset else ["utf-8", "gb18030"]
    text = ""
    for enc in candidates:
        if not enc:
            continue
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if not text:
        text = raw.decode("utf-8", "replace")
    return text, headers


# --------------------------------------------------------------------------
# 本地文件校验
# --------------------------------------------------------------------------
def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size <= MIN_PDF_BYTES:
            return False
        with path.open("rb") as handle:
            return handle.read(5) == PDF_MAGIC
    except OSError:
        return False


def looks_like_html(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            head = handle.read(512).lstrip().lower()
        return head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<head" in head[:64]
    except OSError:
        return False


# --------------------------------------------------------------------------
# 下载单份 PDF
# --------------------------------------------------------------------------
def download(url: str, dest: Path, *, timeout: float, retries: int = MAX_RETRIES) -> dict:
    """下载并校验一份 PDF。

    返回 {"status": "ok"|"skipped"|"failed", "bytes": int, "reason": str}
    """
    if is_valid_pdf(dest):
        return {"status": "skipped", "bytes": dest.stat().st_size, "reason": "已存在且校验通过"}

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_reason = "未知错误"

    for attempt in range(retries + 1):
        if part.exists():
            part.unlink()
        try:
            with part.open("wb") as handle:
                _, headers, total = fetch(url, timeout=timeout, sink=handle.write)
        except urllib.error.HTTPError as exc:
            last_reason = f"HTTP {exc.code} {exc.reason}"
            if exc.code in (403, 401):
                last_reason += "（站点拒绝访问，可能需要登录/换链）"
            if exc.code == 404:
                break  # 404 重试无意义
        except (socket.timeout, TimeoutError):
            last_reason = f"超时（>{timeout:.0f}s）"
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (socket.timeout, TimeoutError)):
                last_reason = f"超时（>{timeout:.0f}s）"
            else:
                last_reason = f"网络错误: {reason}"
        except Exception as exc:  # noqa: BLE001
            last_reason = f"{type(exc).__name__}: {exc}"
        else:
            size = part.stat().st_size
            content_type = headers.get("content-type", "").lower()
            if size <= MIN_PDF_BYTES:
                last_reason = f"文件过小（{size} 字节），疑似错误页"
            elif looks_like_html(part) or "text/html" in content_type:
                last_reason = f"非 PDF（返回 HTML 错误页，Content-Type={content_type or '未知'}）"
            elif not _magic_ok(part):
                last_reason = "非 PDF（文件头不是 %PDF-）"
            else:
                part.replace(dest)
                return {"status": "ok", "bytes": size, "reason": "下载成功"}

        if attempt < retries:
            delay = BACKOFF_SECONDS[min(attempt, len(BACKOFF_SECONDS) - 1)]
            print(f"  [重试] {attempt + 1}/{retries}，{delay:.0f}s 后重试：{last_reason}")
            time.sleep(delay)

    if part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    if dest.exists() and not is_valid_pdf(dest):
        try:
            dest.unlink()  # 清理历史坏文件
        except OSError:
            pass
    return {"status": "failed", "bytes": 0, "reason": last_reason}


def _magic_ok(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(5) == PDF_MAGIC
    except OSError:
        return False


# --------------------------------------------------------------------------
# 官网产品手册页面解析
# --------------------------------------------------------------------------
class _PortalParser(HTMLParser):
    """按 <tr> 聚合“手册名（span）+ PDF 链接（a[href$=.pdf]）”。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[tuple[str, str]] = []
        self._names: list[str] = []
        self._hrefs: list[str] = []
        self._in_span = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        if tag == "tr":
            self._names, self._hrefs = [], []
        elif tag == "span":
            self._in_span, self._buf = True, []
        elif tag == "a":
            href = attr.get("href", "")
            if urllib.parse.urlsplit(href).path.lower().endswith(".pdf"):
                self._hrefs.append(href)

    def handle_data(self, data: str) -> None:
        if self._in_span:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "span" and self._in_span:
            self._in_span = False
            name = "".join(self._buf).strip()
            if name:
                self._names.append(name)
        elif tag == "tr" and self._hrefs:
            self.rows.append((" ".join(self._names).strip(), self._hrefs[0]))


def normalize_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, "")
    )


def sanitize_filename(name: str, *, limit: int = 80) -> str:
    name = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip(" ._")
    return name[:limit] or "未命名手册"


def crawl_portal(*, timeout: float, max_extra: int, out_dir: Path,
                 known_urls: set[str], start_index: int) -> tuple[list[dict], list[dict]]:
    """抓取产品手册下载页。返回 (下载结果, 被过滤项)。"""
    print(f"\n[信息] 抓取官网手册页：{PORTAL_URL}")
    text, headers = fetch_text(PORTAL_URL, timeout=timeout)
    if "html" not in headers.get("content-type", "html"):
        print(f"  [WARN] 返回内容类型为 {headers.get('content-type')!r}，仍尝试解析")

    parser = _PortalParser()
    parser.feed(text)
    rows = parser.rows
    print(f"  解析到 {len(rows)} 条 PDF 链接")

    results: list[dict] = []
    filtered: list[dict] = []
    seen: set[str] = set()
    index = start_index

    for name, href in rows:
        url = urllib.parse.urljoin(PORTAL_BASE, href)
        key = normalize_url(url)
        if key in seen:
            continue
        seen.add(key)

        if key in known_urls:
            filtered.append({"name": name, "url": url, "reason": "与必下清单重复"})
            continue

        blocked = next((kw for kw in BLOCK_KEYWORDS if kw in name or kw in urllib.parse.unquote(url)), None)
        if blocked:
            filtered.append({"name": name, "url": url, "reason": f"命中过滤词「{blocked}」"})
            continue

        if len(results) >= max_extra:
            break

        filename = f"{index:02d}_{sanitize_filename(name)}.pdf"
        index += 1
        dest = out_dir / filename
        print(f"\n[{filename}]")
        print(f"  {url}")
        outcome = download(url, dest, timeout=timeout)
        outcome.update({"file": filename, "url": url, "name": name})
        results.append(outcome)
        _print_single(outcome)

    return results, filtered


# --------------------------------------------------------------------------
# 输出
# --------------------------------------------------------------------------
def _print_single(result: dict) -> None:
    if result["status"] == "ok":
        print(f"  [OK] {mb(result['bytes'])} MB")
    elif result["status"] == "skipped":
        print(f"  [SKIP] 已存在 {mb(result['bytes'])} MB")
    else:
        print(f"  [FAIL] {result['reason']}")


def print_table(title: str, rows: list[tuple[str, ...]], headers: tuple[str, ...]) -> None:
    if not rows:
        print(f"\n{title}\n  （无）")
        return
    widths = [text_width(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], text_width(cell))
    line = "  ".join(pad(h, widths[i]) for i, h in enumerate(headers))
    print(f"\n{title}")
    print("  " + line)
    print("  " + "-" * text_width(line))
    for row in rows:
        print("  " + "  ".join(pad(cell, widths[i]) for i, cell in enumerate(row)))


def main() -> int:
    parser = argparse.ArgumentParser(description="批量下载宝钢公开 PDF 语料（仅标准库）")
    parser.add_argument("--crawl-portal", action="store_true", help="抓取官网产品手册页并追加下载")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出目录（默认 data/raw_pdf）")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="单次请求超时秒数")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="失败重试次数（默认 2）")
    parser.add_argument("--max-extra", type=int, default=MAX_EXTRA_MANUALS,
                        help="官网手册最多追加份数（默认 15）")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("SteelRAG 语料下载：宝钢公开 PDF")
    print("=" * 78)
    print(f"输出目录: {out_dir}")
    print(f"超时/重试: {args.timeout:.0f}s / {args.retries} 次")

    mandatory_results: list[dict] = []
    print("\n" + "=" * 78)
    print("一、必下清单（13 份）")
    print("=" * 78)
    for filename, url in MANDATORY:
        dest = out_dir / filename
        print(f"\n[{filename}]")
        print(f"  {url}")
        outcome = download(url, dest, timeout=args.timeout, retries=args.retries)
        outcome.update({"file": filename, "url": url})
        mandatory_results.append(outcome)
        _print_single(outcome)

    known_urls = {normalize_url(url) for _, url in MANDATORY}

    portal_results: list[dict] = []
    portal_filtered: list[dict] = []
    if args.crawl_portal:
        print("\n" + "=" * 78)
        print("二、官网产品手册（--crawl-portal）")
        print("=" * 78)
        try:
            portal_results, portal_filtered = crawl_portal(
                timeout=args.timeout,
                max_extra=args.max_extra,
                out_dir=out_dir,
                known_urls=known_urls,
                start_index=len(MANDATORY) + 1,
            )
        except Exception as exc:  # noqa: BLE001 - 抓取失败不应影响必下清单结果
            print(f"[FAIL] 官网手册页抓取失败: {type(exc).__name__}: {exc}")
            portal_results = []
            portal_filtered = []

    # ----------------------------- 汇总 -----------------------------
    all_results = mandatory_results + portal_results
    ok = [r for r in all_results if r["status"] in ("ok", "skipped")]
    new_ok = [r for r in all_results if r["status"] == "ok"]
    skipped = [r for r in all_results if r["status"] == "skipped"]
    failed = [r for r in all_results if r["status"] == "failed"]

    print("\n" + "=" * 78)
    print("下载汇总")
    print("=" * 78)
    print(f"成功: {len(new_ok)} 份新下载 | 跳过: {len(skipped)} 份已存在 | 失败: {len(failed)} 份")
    total_mb = sum(r["bytes"] for r in ok) / (1024 * 1024)
    print(f"本地合计: {total_mb:.2f} MB")

    print_table(
        "成功清单（新下载）",
        [(r["file"], mb(r["bytes"])) for r in new_ok],
        ("文件名", "大小/MB"),
    )
    print_table(
        "跳过清单（已存在且校验通过）",
        [(r["file"], mb(r["bytes"])) for r in skipped],
        ("文件名", "大小/MB"),
    )
    print_table(
        "失败清单",
        [(r["file"], r["reason"]) for r in failed],
        ("文件名", "失败原因"),
    )
    if portal_filtered:
        print_table(
            "官网手册过滤清单（刻意保留知识盲区/去重）",
            [(item["name"] or item["url"], item["reason"]) for item in portal_filtered],
            ("手册名", "过滤原因"),
        )

    print("\n" + "=" * 78)
    mandatory_failed = [r for r in mandatory_results if r["status"] == "failed"]
    if not mandatory_failed and not failed:
        print("[PASS] 全部目标 PDF 已就绪。")
        return 0
    if not mandatory_failed:
        print("[PASS] 必下清单 13 份全部就绪；官网手册有失败项，可按上表补链。")
        return 0
    print(f"[FAIL] 必下清单有 {len(mandatory_failed)} 份失败，请按上表补链后重跑。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
