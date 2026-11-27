# -*- coding: utf-8 -*-
"""SteelRAG 工程化终端 CLI（rich）。

支持：
    python scripts/ask.py -q "问题"
    python scripts/ask.py              # 交互式循环，exit/quit 退出
    python scripts/ask.py -q "问题" --debug
"""

from __future__ import annotations

import argparse
import sys

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from steelrag import config
from steelrag.rag.engine import RAGEngine
from steelrag.types import AnswerResult, Citation


def _status_panel(result: AnswerResult) -> Panel:
    grounded = result.grounded
    if result.retrieval_only:
        color = "cyan"
        title = "RETRIEVAL-ONLY"
    else:
        color = "green" if grounded else "red"
        title = "GROUNDED" if grounded else "REFUSED"

    vector_top = (
        result.gate.vector_top1
        if result.gate.vector_top1 is not None
        else result.gate.top_similarity
    )
    line = Text()
    line.append(title, style=f"bold {color}")
    line.append(f"   {result.gate.stage}", style="bold magenta")
    line.append(
        f"   vector {vector_top:.4f}"
        f"   |   Tier-1 阈值 {result.gate.threshold:.2f}",
        style="bold white",
    )
    if result.gate.rerank_top1 is not None:
        rerank_limit = result.gate.rerank_threshold or 0.0
        line.append(
            f"   |   rerank {result.gate.rerank_top1:.4f}"
            f"（Tier-2 阈值 {rerank_limit:.2f}）",
            style="bold white",
        )
    if result.rerank_fallback:
        line.append("   |   ⚠ Rerank 降级为 RRF", style="bold yellow")
    return Panel(
        line,
        title="检索置信度",
        subtitle=result.gate.reason,
        border_style=color,
        padding=(0, 1),
    )


def _answer_panel(result: AnswerResult) -> Panel:
    color = "green" if result.grounded else "yellow"
    title = "回答" if result.grounded else "拒答"
    return Panel(
        Markdown(result.answer),
        title=title,
        border_style=color,
        padding=(1, 2),
    )


def _citation_table(citations: list[Citation]) -> Table:
    table = Table(
        title="溯源引用",
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        expand=True,
        show_lines=False,
    )
    table.add_column("#", justify="right", width=3, no_wrap=True)
    table.add_column("文档名", overflow="fold", max_width=32)
    table.add_column("章节路径", overflow="fold", ratio=2)
    table.add_column("起止行号", justify="center", no_wrap=True)
    table.add_column("相似度", justify="right", no_wrap=True)
    table.add_column("类型", justify="center", no_wrap=True)

    for citation in citations:
        similarity_style = "green" if citation.similarity >= 0.45 else "yellow"
        table.add_row(
            str(citation.index),
            citation.doc_name,
            citation.heading_path or "（无标题）",
            f"{citation.start_line}-{citation.end_line}",
            Text(f"{citation.similarity:.4f}", style=similarity_style),
            citation.chunk_type,
        )
    if not citations:
        table.add_row("-", "无召回结果", "-", "-", "-", "-")
    return table


def _metrics_line(result: AnswerResult) -> Text:
    timings = result.timings
    usage = result.usage
    text = Text()
    text.append("耗时 ", style="bold")
    text.append(
        f"embed {timings.embed_ms:.0f}ms | retrieve {timings.retrieve_ms:.0f}ms | "
        f"llm {timings.llm_ms:.0f}ms | total {timings.total_ms:.0f}ms",
        style="white",
    )
    text.append("    tokens ", style="bold")
    text.append(
        f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
        f"total={usage.total_tokens}",
        style="white",
    )
    text.append("    估算费用 ", style="bold")
    text.append(f"¥{result.cost_cny:.6f} CNY", style="white")
    if result.retrieval_only:
        text.append("    （仅检索模式，未调用 LLM）", style="dim")
    elif not result.grounded:
        text.append("    （门控拦截，未调用 LLM）", style="dim")
    if result.rerank_fallback:
        text.append(
            f"\n⚠ 精排服务异常，已自动降级为 RRF："
            f"{result.rerank_error or '未知错误'}",
            style="bold yellow",
        )
    return text


def _debug_panel(result: AnswerResult) -> Panel:
    table = Table(
        title=f"DEBUG：召回 Top-{len(result.retrieved)} 片段摘要",
        box=box.MINIMAL_DOUBLE_HEAD,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("#", justify="right", width=3)
    table.add_column("文档 / 行号", max_width=30, overflow="fold")
    table.add_column("vector", justify="right", width=8)
    table.add_column("bm25 / RRF", justify="right", width=12)
    table.add_column("rerank", justify="right", width=8)
    table.add_column("片段摘要", ratio=3, overflow="fold")

    for index, chunk in enumerate(result.retrieved, 1):
        preview = " ".join(chunk.text.split())
        if len(preview) > 160:
            preview = preview[:157] + "..."
        vector_text = (
            f"{chunk.vector_score:.4f}"
            if chunk.vector_score is not None
            else "—"
        )
        bm25_text = (
            f"B{chunk.bm25_rank} / {(chunk.rrf_score or 0.0):.4f}"
            if chunk.bm25_rank is not None
            else f"— / {(chunk.rrf_score or 0.0):.4f}"
        )
        rerank_text = (
            f"{chunk.rerank_score:.4f}"
            if chunk.rerank_score is not None
            else "—"
        )
        table.add_row(
            str(index),
            f"{chunk.doc_name}\nL{chunk.start_line}-{chunk.end_line}",
            vector_text,
            bm25_text,
            rerank_text,
            preview or "（空）",
        )
    if not result.retrieved:
        table.add_row("-", "-", "-", "-", "-", "无召回结果")

    if result.retrieval_only:
        prompt_info = "仅检索模式：未构建/未发送 Prompt（Prompt 字符数 0）"
    elif result.grounded:
        prompt_info = f"送入 LLM 的 Prompt 字符数：{result.prompt_chars}"
    else:
        prompt_info = "门控拒答，未构建/未发送 Prompt（Prompt 字符数 0）"
    if result.rerank_fallback:
        prompt_info += f"；Rerank 降级：{result.rerank_error or '未知错误'}"
    return Panel(
        table,
        title="DEBUG",
        subtitle=prompt_info,
        border_style="magenta",
    )


def render_result(console: Console, result: AnswerResult, debug: bool = False) -> None:
    console.print("")
    console.print(_status_panel(result))
    if result.retrieval_only:
        console.print(
            Panel(
                "仅检索模式：未调用 LLM，证据与打分如下。",
                title="仅检索",
                border_style="cyan",
                padding=(0, 1),
            )
        )
    else:
        console.print(_answer_panel(result))
    console.print(_citation_table(result.citations))
    console.print(_metrics_line(result))
    if debug:
        console.print(_debug_panel(result))


def _build_engine(args: argparse.Namespace) -> RAGEngine:
    v2 = not args.v1
    threshold = args.threshold
    if threshold is None:
        threshold = (
            config.SIMILARITY_THRESHOLD
            if v2
            else config.V1_SIMILARITY_THRESHOLD
        )
    return RAGEngine(
        top_k=args.top_k,
        threshold=threshold,
        collection_name=args.collection,
        v2=v2,
        rerank=not args.no_rerank,
        diversity=not args.no_diversity,
        rerank_threshold=args.rerank_threshold,
    )


def _answer_once(
    console: Console,
    engine: RAGEngine,
    question: str,
    debug: bool,
    retrieval_only: bool = False,
) -> None:
    try:
        result = engine.answer(question, retrieval_only=retrieval_only)
    except Exception as exc:
        console.print(
            Panel(
                f"{type(exc).__name__}: {exc}",
                title="[red]问答失败[/red]",
                border_style="red",
            )
        )
        return
    render_result(console, result, debug=debug)


def _interactive(console: Console, engine: RAGEngine, args: argparse.Namespace) -> int:
    mode = "V2" if engine.v2 else "V1"
    console.print(
        Panel.fit(
            f"[bold cyan]SteelRAG {mode}[/bold cyan]  钢铁文档检索增强问答\n"
            f"collection=[white]{args.collection}[/white]  "
            f"Top-K=[white]{args.top_k}[/white]  "
            f"Tier-1阈值=[white]{engine.threshold:.2f}[/white]  "
            f"Tier-2阈值=[white]{engine.rerank_threshold:.2f}[/white]\n"
            f"[dim]模式：{'混合检索+精排' if engine.v2 else 'V1 单标准号向量检索'}；"
            "输入问题后回车，exit/quit 退出。[/dim]",
            border_style="cyan",
        )
    )

    while True:
        try:
            question = Prompt.ask("\n[bold cyan]问题[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]已退出。[/dim]")
            return 0
        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            console.print("[dim]已退出。[/dim]")
            return 0
        _answer_once(
            console,
            engine,
            question,
            debug=args.debug,
            retrieval_only=args.retrieval_only,
        )
        console.print(Rule(style="dim"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SteelRAG V2 在线问答")
    parser.add_argument("-q", "--question", default=None, help="单次提问；省略则进入交互模式")
    parser.add_argument("--debug", action="store_true", help="打印 Top-K 片段分数、摘要与 Prompt 字符数")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="仅检索+门控，不调用 DeepSeek 生成（零生成费用）",
    )
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help=f"召回数量，默认 {config.TOP_K}")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Tier-1 向量阈值；默认 V2 "
            f"{config.SIMILARITY_THRESHOLD:.2f} / V1 "
            f"{config.V1_SIMILARITY_THRESHOLD:.2f}"
        ),
    )
    parser.add_argument(
        "--rerank-threshold",
        type=float,
        default=config.RERANK_THRESHOLD,
        help=f"Tier-2 精排阈值，默认 {config.RERANK_THRESHOLD:.2f}",
    )
    parser.add_argument(
        "--v1", action="store_true",
        help="回退 V1：单标准号过滤 + 纯向量检索，不启用 BM25/Reranker/防霸榜",
    )
    parser.add_argument(
        "--no-rerank", action="store_true",
        help="关闭 Reranker，仅使用 BM25+向量 RRF 融合（仍保留双层门控 Tier-1）",
    )
    parser.add_argument(
        "--no-diversity", action="store_true",
        help="关闭跨文档防霸榜规则",
    )
    parser.add_argument("--collection", default=config.COLLECTION_NAME, help="Chroma collection 名称")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    try:
        engine = _build_engine(args)
    except Exception as exc:
        console.print(
            Panel(
                f"初始化失败：{type(exc).__name__}: {exc}\n\n"
                "请确认：1) .env 中两个 API Key 已配置；"
                "2) 已运行 python scripts/build_index.py 完成建库。",
                title="[red]SteelRAG 启动失败[/red]",
                border_style="red",
            )
        )
        return 1

    if args.question:
        _answer_once(
            console,
            engine,
            args.question,
            debug=args.debug,
            retrieval_only=args.retrieval_only,
        )
        return 0
    return _interactive(console, engine, args)


if __name__ == "__main__":
    raise SystemExit(main())
