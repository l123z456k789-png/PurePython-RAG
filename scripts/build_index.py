#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段二入口：全量切分、安全门控、向量化并重建 Chroma。

用法：
    python scripts/build_index.py --dry-run
    python scripts/build_index.py
    python scripts/build_index.py --max-chunks 8000
    python scripts/build_index.py --sync --md-dir data/clean_md/batch02_202611_steel20 --collection steel_batch02
    python scripts/build_index.py --sync --init-manifest --md-dir ... --collection ...

门控规则：
    切分后总块数 <= --max-chunks 才允许调用 Embedding API；
    超过上限立即中止，并打印各文档块数排名，等待人工裁剪。

增量同步规则：
    以 data/chroma/manifest_<collection>.json 记录每个 doc_name 的 SHA-256；
    未改文档 0 次 Embedding；修改文档先完成切分+Embedding，再替换旧块。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from steelrag import config
from steelrag.ingest.loader import load_documents
from steelrag.ingest.pipeline import (
    ChunkLimitExceeded,
    ManifestMissingError,
    build_chunks,
    build_index,
    initialize_manifest,
    resolve_md_dir,
    sync_documents,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _print_summary(summary: dict, top_docs: int = 30) -> None:
    print("")
    print("=" * 78)
    print("切分统计（调用 Embedding API 之前）")
    print("=" * 78)
    print(f"文档数        : {summary['documents']}")
    print(f"总 Chunk 数   : {summary['total_chunks']}")
    print(f"平均字符数    : {summary['avg_chars']}")
    print(f"最大字符数    : {summary['max_chars']}")
    print(f"最小字符数    : {summary['min_chars']}")

    print("\n切分策略分布:")
    for name, count in summary["strategy_counts"].items():
        print(f"  {name:<24} {count:>6}")

    print("\nChunk 类型分布:")
    for name, count in summary["type_counts"].items():
        print(f"  {name:<24} {count:>6}")

    print(f"\n各文档块数排名（前 {top_docs}）:")
    for index, (name, count) in enumerate(summary["per_doc_counts"][:top_docs], 1):
        print(f"  {index:>2}. {count:>5}  {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="SteelRAG 阶段二：离线全量建库")
    parser.add_argument("--dry-run", action="store_true", help="只切分与统计，不调用 Embedding API")
    parser.add_argument("--max-chunks", type=int, default=config.MAX_CHUNKS,
                        help=f"总块数安全上限，默认 {config.MAX_CHUNKS}")
    parser.add_argument("--collection", default=config.COLLECTION_NAME,
                        help=f"Chroma collection 名称，默认 {config.COLLECTION_NAME}")
    parser.add_argument("--md-dir", default=None,
                        help="只加载该目录下的 .md（不递归）。默认 data/raw_md；"
                             "按批次建库时传 data/raw_md/batch02_202611_steel20")
    parser.add_argument("--max-chars", type=int, default=config.CHUNK_MAX_CHARS,
                        help="单块硬上限字符数")
    parser.add_argument("--target-chars", type=int, default=config.CHUNK_TARGET_CHARS,
                        help="单块目标字符数")
    parser.add_argument("--sync", action="store_true",
                        help="文档级增量同步：只处理新增/修改/删除的 doc_name")
    parser.add_argument("--init-manifest", action="store_true",
                        help="与 --sync 搭配：只根据现有 collection 与源文件生成 manifest，"
                             "不改写 Chroma，用于安全接管无 manifest 的旧库")
    parser.add_argument("--keep-missing", action="store_true",
                        help="增量同步时不删除“源目录中已不存在”的文档")
    args = parser.parse_args()
    if args.init_manifest and not args.sync:
        parser.error("--init-manifest 必须与 --sync 一起使用")

    try:
        md_dir = resolve_md_dir(args.md_dir)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    started = time.perf_counter()
    print("=" * 78)
    print("SteelRAG 阶段二：离线全量建库")
    print("=" * 78)
    print(f"项目根目录 : {PROJECT_ROOT}")
    print(f"Markdown   : {md_dir}")
    print(f"扫描范围   : 仅该目录下的 *.md（不递归子目录、不跨批次合并）")
    print(f"Chroma     : {config.CHROMA_DIR}")
    print(f"安全上限   : {args.max_chunks} chunks")
    print(f"模式       : {'DRY-RUN（不调用 API）' if args.dry_run else '全量建库'}")

    try:
        documents = load_documents(md_dir)
    except Exception as exc:
        print(f"[FAIL] 加载 Markdown 失败：{type(exc).__name__}: {exc}")
        print(
            "       按批次建库请显式指定 --md-dir，"
            "例如 --md-dir data/raw_md/batch02_202611_steel20"
        )
        return 1

    print(f"[OK] 加载 {len(documents)} 份 Markdown")

    if args.sync:
        print("")
        print("=" * 78)
        print("文档级增量同步")
        print("=" * 78)
        print(f"manifest   : {config.CHROMA_DIR / f'manifest_{args.collection}.json'}")
        if args.init_manifest:
            if args.dry_run:
                print("[WARN] --init-manifest 会写入 manifest 文件；"
                      "不会调用 Embedding，也不会改写 Chroma。")
            try:
                initialize_manifest(args.collection, documents)
            except Exception as exc:
                print(f"[FAIL] 初始化 manifest 失败：{type(exc).__name__}: {exc}")
                return 1
            print("[INFO] 清单已生成。请确认后运行 --sync（去掉 --init-manifest）。")
            return 0

        try:
            stats = sync_documents(
                documents,
                collection_name=args.collection,
                dry_run=args.dry_run,
                delete_missing=not args.keep_missing,
            )
        except ManifestMissingError as exc:
            print(f"[STOP] {exc}")
            return 2
        except Exception as exc:
            print(f"[FAIL] 增量同步失败：{type(exc).__name__}: {exc}")
            return 1

        for detail in stats.details:
            print(
                f"  {detail.action:<14} {detail.doc_name} "
                f"chunks={detail.chunk_count} embedded={detail.embedded_chunks}"
            )
        print("")
        print(f"未改文档          : {stats.unchanged}")
        print(f"新增文档          : {stats.added}")
        print(f"修改文档          : {stats.updated}")
        print(f"删除文档          : {stats.deleted}")
        print(f"Embedding chunks  : {stats.embedded_chunks}")
        print(f"collection.count  : {stats.collection_count}")
        print(f"耗时              : {stats.duration_sec:.1f}s")
        if stats.dry_run:
            print("[DRY-RUN] 未调用 Embedding API，未写入 Chroma。")
        print("=" * 78)
        return 0

    try:
        chunks, summary, split_sec = build_chunks(
            documents,
            max_chunks=args.max_chunks,
            max_chars=args.max_chars,
            target_chars=args.target_chars,
        )
    except ChunkLimitExceeded as exc:
        _print_summary(exc.summary)
        print("")
        print("=" * 78)
        print(f"[STOP] {exc}")
        print("       已避免调用 Embedding API，未产生任何费用。")
        print("       请根据上面的文档块数排名决定裁剪/调大上限后重新运行。")
        print("=" * 78)
        return 2
    except Exception as exc:
        print(f"[FAIL] 切分失败：{type(exc).__name__}: {exc}")
        return 1

    _print_summary(summary)
    print(f"\n切分耗时: {split_sec:.1f}s")

    if args.dry_run:
        print("\n[DRY-RUN] 未调用 Embedding API，未写入 Chroma。")
        return 0

    try:
        stats = build_index(
            documents,
            chunks,
            summary,
            split_sec,
            collection_name=args.collection,
        )
    except Exception as exc:
        print(f"[FAIL] 建库失败：{type(exc).__name__}: {exc}")
        return 1

    elapsed = time.perf_counter() - started
    print("")
    print("=" * 78)
    print("建库完成")
    print("=" * 78)
    print(f"入库文档数        : {stats.document_count}")
    print(f"入库 Chunk 数     : {stats.chunk_count}")
    print(f"collection.count  : {stats.collection_count}")
    print(f"切分耗时          : {stats.split_sec:.1f}s")
    print(f"向量化耗时        : {stats.embed_sec:.1f}s")
    print(f"Chroma 写入耗时   : {stats.write_sec:.1f}s")
    print(f"总耗时            : {stats.total_sec:.1f}s（脚本观测 {elapsed:.1f}s）")
    print(f"Chroma 目录大小   : {stats.chroma_dir_bytes / 1024 / 1024:.1f} MB")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
