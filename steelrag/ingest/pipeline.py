# -*- coding: utf-8 -*-
"""阶段二建库流水线：切分 -> 安全门控 -> 批量向量化 -> 重建 Chroma。

本模块只写 Chroma，不 import steelrag.rag。
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings

from steelrag import config
from steelrag.ingest.embedder import Embedder
from steelrag.ingest.loader import extract_metadata, load_documents
from steelrag.ingest.splitter import split_document, summarize_chunks
from steelrag.types import Chunk, Document

CHROMA_ADD_BATCH_SIZE = 256
MANIFEST_VERSION = 1


class ChunkLimitExceeded(RuntimeError):
    """切分后的总块数超过安全上限，禁止调用 Embedding API。"""

    def __init__(self, summary: dict[str, object], limit: int) -> None:
        self.summary = summary
        self.limit = limit
        super().__init__(
            f"总块数 {summary.get('total_chunks')} 超过安全上限 {limit}，已中止。"
        )


@dataclass
class BuildStats:
    document_count: int
    chunk_count: int
    split_sec: float
    embed_sec: float
    write_sec: float
    total_sec: float
    collection_count: int
    chroma_dir_bytes: int
    summary: dict[str, object]


def resolve_md_dir(md_dir: str | Path | None = None) -> Path:
    """解析 --md-dir 目标目录。

    - 未指定时沿用 config.RAW_MD_DIR（保持旧行为）；
    - 相对路径按项目根目录解析；
    - 只认传入的那一个目录，不做任何跨批次搜索/递归。
    """

    if md_dir is None or not str(md_dir).strip():
        return config.RAW_MD_DIR

    path = Path(str(md_dir).strip()).expanduser()
    if not path.is_absolute():
        path = config.PROJECT_ROOT / path
    path = path.resolve()

    if path.exists() and not path.is_dir():
        raise NotADirectoryError(f"Markdown 路径不是目录: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"Markdown 目录不存在: {path}")
    return path


def build_chunks(
    documents: list[Document],
    *,
    max_chunks: int | None = None,
    max_chars: int | None = None,
    target_chars: int | None = None,
    min_chars: int | None = None,
    overlap: int | None = None,
) -> tuple[list[Chunk], dict[str, object], float]:
    """全量切分并做安全门控；超过上限时抛 ChunkLimitExceeded。"""

    limit = max_chunks or config.MAX_CHUNKS
    started = time.perf_counter()
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            split_document(
                document,
                max_chars=max_chars,
                target_chars=target_chars,
                min_chars=min_chars,
                overlap=overlap,
            )
        )
    elapsed = time.perf_counter() - started
    summary = summarize_chunks(chunks)
    if len(chunks) > limit:
        raise ChunkLimitExceeded(summary, limit)
    return chunks, summary, elapsed


def _iter_batches(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def open_chroma_client() -> chromadb.PersistentClient:
    config.ensure_data_dirs()
    return chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def rebuild_collection(
    client: chromadb.PersistentClient,
    collection_name: str | None = None,
):
    """删除旧 collection，并以余弦距离空间重新创建。"""

    name = collection_name or config.COLLECTION_NAME
    try:
        client.delete_collection(name)
        print(f"[INFO] 已删除旧 collection: {name}")
    except Exception:
        pass

    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": config.HNSW_SPACE},
    )
    metadata = dict(collection.metadata or {})
    space = metadata.get("hnsw:space")
    if space != config.HNSW_SPACE:
        raise RuntimeError(
            f"Chroma collection 距离空间异常：期望 {config.HNSW_SPACE}，"
            f"实际 {space!r}，metadata={metadata}"
        )
    print(f"[INFO] 已创建 collection: {name} | hnsw:space={space}")
    return collection


def build_index(
    documents: list[Document],
    chunks: list[Chunk],
    summary: dict[str, object],
    split_sec: float,
    *,
    collection_name: str | None = None,
    embedder: Embedder | None = None,
) -> BuildStats:
    """向量化并重建 Chroma。调用前必须已经通过安全上限门控。"""

    if not chunks:
        raise RuntimeError("没有可入库的 chunk。")

    total_started = time.perf_counter()
    embedder = embedder or Embedder()
    name = collection_name or config.COLLECTION_NAME

    print("")
    print(f"[1/3] 批量向量化：{len(chunks)} chunks | model={embedder.model} | "
          f"batch_size={embedder.batch_size}")

    last_reported = {"percent": -1}

    def progress(done: int, total: int) -> None:
        percent = int(done * 100 / total)
        bucket = percent // 10 * 10
        if bucket > last_reported["percent"] or done == total:
            last_reported["percent"] = bucket
            print(f"      embedding {done}/{total} ({percent:3d}%)", flush=True)

    embed_started = time.perf_counter()
    vectors = embedder.embed_texts(
        [chunk.embed_text for chunk in chunks],
        progress=progress,
        label="建库",
    )
    embed_sec = time.perf_counter() - embed_started
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"向量数量异常：chunks={len(chunks)}，vectors={len(vectors)}"
        )
    print(f"[OK] 向量化完成，耗时 {embed_sec:.1f}s")

    print(f"[2/3] 写入 Chroma：{config.CHROMA_DIR}")
    client = open_chroma_client()
    collection = rebuild_collection(client, name)

    write_started = time.perf_counter()
    for batch in _iter_batches(list(zip(chunks, vectors)), CHROMA_ADD_BATCH_SIZE):
        ids = [chunk.chunk_id for chunk, _ in batch]
        documents_text = [chunk.text for chunk, _ in batch]
        embeddings = [vector for _, vector in batch]
        metadatas = [chunk.metadata for chunk, _ in batch]
        collection.add(
            ids=ids,
            documents=documents_text,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    write_sec = time.perf_counter() - write_started

    collection_count = collection.count()
    if collection_count != len(chunks):
        raise RuntimeError(
            f"Chroma 写入条数异常：期望 {len(chunks)}，实际 {collection_count}"
        )
    metadata = dict(collection.metadata or {})
    print(
        f"[OK] Chroma 写入完成：{collection_count} 条 | "
        f"hnsw:space={metadata.get('hnsw:space')} | {write_sec:.1f}s"
    )

    total_sec = time.perf_counter() - total_started + split_sec
    stats = BuildStats(
        document_count=len(documents),
        chunk_count=len(chunks),
        split_sec=split_sec,
        embed_sec=embed_sec,
        write_sec=write_sec,
        total_sec=total_sec,
        collection_count=collection_count,
        chroma_dir_bytes=_directory_size(config.CHROMA_DIR),
        summary=summary,
    )

    # 落一份机器可读报告，便于阶段四评测引用。
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.REPORT_DIR / "build_report.json"
    report_path.write_text(
        json.dumps(
            {
                "collection": name,
                "document_count": stats.document_count,
                "chunk_count": stats.chunk_count,
                "split_sec": round(stats.split_sec, 2),
                "embed_sec": round(stats.embed_sec, 2),
                "write_sec": round(stats.write_sec, 2),
                "total_sec": round(stats.total_sec, 2),
                "collection_count": stats.collection_count,
                "chroma_dir_bytes": stats.chroma_dir_bytes,
                "summary": stats.summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    # 全量重建后同步生成 manifest，并让在线 BM25 缓存立即失效。
    initialize_manifest(
        name,
        documents,
        client=client,
        embed_model=embedder.model,
    )
    _invalidate_bm25(name)

    print(f"[INFO] 建库报告: {report_path}")
    return stats


# ===== 文档级增量同步 =====


class ManifestMissingError(RuntimeError):
    """已有 collection 但缺少 manifest，拒绝自动接管以避免误删。"""


@dataclass
class DocumentSyncResult:
    doc_name: str
    action: str  # added / updated / unchanged / deleted
    chunk_count: int
    embedded_chunks: int


@dataclass
class SyncStats:
    collection: str
    added: int
    updated: int
    deleted: int
    unchanged: int
    embedded_chunks: int
    collection_count: int
    duration_sec: float
    dry_run: bool = False
    changed_documents: list[str] = field(default_factory=list)
    details: list[DocumentSyncResult] = field(default_factory=list)


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _normalize_text(text: str) -> str:
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if value.startswith("\ufeff"):
        value = value[1:]
    return value


def _doc_hash(text: str) -> str:
    return hashlib.sha256(_normalize_text(text).encode("utf-8")).hexdigest()


def manifest_path(
    collection_name: str,
    *,
    chroma_dir: str | Path | None = None,
) -> Path:
    base = Path(chroma_dir) if chroma_dir else config.CHROMA_DIR
    return base / f"manifest_{collection_name}.json"


def _new_manifest(collection_name: str, embed_model: str) -> dict:
    return {
        "version": MANIFEST_VERSION,
        "collection": collection_name,
        "embed_model": embed_model,
        "updated_at": _now_iso(),
        "documents": {},
    }


def load_manifest(path: str | Path) -> dict:
    manifest_file = Path(path)
    if not manifest_file.is_file():
        return {"version": MANIFEST_VERSION, "documents": {}}
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - manifest 损坏时必须显式报错
        raise RuntimeError(
            f"manifest 解析失败: {manifest_file}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"manifest 格式异常（期望 JSON object）: {manifest_file}")
    if not isinstance(data.get("documents"), dict):
        data["documents"] = {}
    return data


def save_manifest(manifest: dict, path: str | Path) -> None:
    manifest_file = Path(path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest["version"] = MANIFEST_VERSION
    manifest["updated_at"] = _now_iso()
    payload = json.dumps(manifest, ensure_ascii=False, indent=2)
    tmp = manifest_file.with_name(manifest_file.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(manifest_file)


def _invalidate_bm25(collection_name: str) -> None:
    try:
        from steelrag.rag.bm25 import invalidate_bm25_cache

        invalidate_bm25_cache(collection_name)
    except Exception as exc:  # noqa: BLE001 - 缓存失效失败不应掩盖主流程结果
        print(f"[WARN] 刷新 BM25 缓存失败：{type(exc).__name__}: {exc}")


def _get_or_create_collection(client, collection_name: str):
    try:
        collection = client.get_collection(collection_name)
    except Exception:
        collection = client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": config.HNSW_SPACE},
        )
    metadata = dict(collection.metadata or {})
    space = metadata.get("hnsw:space")
    if space is not None and space != config.HNSW_SPACE:
        raise RuntimeError(
            f"collection {collection_name!r} 的距离空间为 {space!r}，"
            f"期望 {config.HNSW_SPACE!r}，无法安全增量写入。"
        )
    return collection


def _count_by_doc(collection) -> Counter[str]:
    data = collection.get(include=["metadatas"])
    counts: Counter[str] = Counter()
    for metadata in data.get("metadatas") or []:
        if not metadata:
            continue
        counts[str(metadata.get("doc_name", ""))] += 1
    return counts


def _add_chunks(collection, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    if len(chunks) != len(vectors):
        raise RuntimeError(
            f"向量数量异常：chunks={len(chunks)}，vectors={len(vectors)}"
        )
    for batch in _iter_batches(
        list(zip(chunks, vectors)), CHROMA_ADD_BATCH_SIZE
    ):
        collection.add(
            ids=[chunk.chunk_id for chunk, _ in batch],
            documents=[chunk.text for chunk, _ in batch],
            embeddings=[vector for _, vector in batch],
            metadatas=[chunk.metadata for chunk, _ in batch],
        )


def _split_for_sync(document: Document) -> list[Chunk]:
    chunks = split_document(document)
    if not chunks:
        raise RuntimeError(f"文档 {document.doc_name!r} 切分后没有可入库的 chunk。")
    return chunks


def _embed_chunks(embedder: Embedder, chunks: list[Chunk]) -> list[list[float]]:
    vectors = embedder.embed_texts(
        [chunk.embed_text for chunk in chunks],
        label="增量同步",
    )
    if len(vectors) != len(chunks):
        raise RuntimeError(
            f"向量数量异常：chunks={len(chunks)}，vectors={len(vectors)}"
        )
    return vectors


def _manifest_entry(
    document: Document,
    chunks: list[Chunk],
    embed_model: str,
) -> dict:
    return {
        "source_file": document.source_file,
        "doc_hash": _doc_hash(document.text),
        "chunk_count": len(chunks),
        "embed_model": embed_model,
        "updated_at": _now_iso(),
    }


def _adopt_existing_collection(
    collection_name: str,
    collection,
    path: Path,
    *,
    embed_model: str,
) -> dict:
    """为无 manifest 的已有 collection 生成安全清单（不读/写向量）。"""

    counts = _count_by_doc(collection)
    manifest = _new_manifest(collection_name, embed_model)
    for doc_name, count in counts.items():
        manifest["documents"][doc_name] = {
            "source_file": "",
            "doc_hash": "",
            "chunk_count": int(count),
            "embed_model": embed_model,
            "updated_at": _now_iso(),
        }
    save_manifest(manifest, path)
    return manifest


def initialize_manifest(
    collection_name: str,
    documents: list[Document],
    *,
    client=None,
    manifest_file: str | Path | None = None,
    embed_model: str | None = None,
) -> dict:
    """只根据现有 collection 与源文件生成 manifest，不改写 Chroma。"""

    name = collection_name
    client = client or open_chroma_client()
    collection = _get_or_create_collection(client, name)
    path = (
        Path(manifest_file)
        if manifest_file
        else manifest_path(name)
    )
    model = embed_model or config.EMBED_MODEL
    counts = _count_by_doc(collection)
    manifest = _new_manifest(name, model)
    incoming = {document.doc_name: document for document in documents}
    for doc_name, document in incoming.items():
        manifest["documents"][doc_name] = {
            "source_file": document.source_file,
            "doc_hash": _doc_hash(document.text),
            "chunk_count": int(counts.get(doc_name, 0)),
            "embed_model": model,
            "updated_at": _now_iso(),
        }
    for doc_name, count in counts.items():
        if doc_name in manifest["documents"]:
            continue
        manifest["documents"][doc_name] = {
            "source_file": "",
            "doc_hash": "",
            "chunk_count": int(count),
            "embed_model": model,
            "updated_at": _now_iso(),
        }
    save_manifest(manifest, path)
    print(
        f"[INFO] 已初始化 manifest: {path} "
        f"({len(manifest['documents'])} docs, 未调用 Embedding API)"
    )
    return manifest


def sync_documents(
    documents: list[Document] | None = None,
    *,
    collection_name: str | None = None,
    md_dir: str | Path | None = None,
    embedder: Embedder | None = None,
    client=None,
    manifest_file: str | Path | None = None,
    delete_missing: bool = True,
    dry_run: bool = False,
) -> SyncStats:
    """文档级增量同步：未改跳过，新增/修改/删除按 doc_name 生效。"""

    started = time.perf_counter()
    name = collection_name or config.COLLECTION_NAME
    if documents is None:
        documents = load_documents(resolve_md_dir(md_dir))
    if not documents:
        raise RuntimeError("没有可同步的文档。")

    client = client or open_chroma_client()
    collection = _get_or_create_collection(client, name)
    path = (
        Path(manifest_file)
        if manifest_file
        else manifest_path(name)
    )

    if not path.is_file() and int(collection.count()) > 0:
        raise ManifestMissingError(
            f"collection {name!r} 已有 {collection.count()} 个 chunks，"
            f"但缺少 manifest: {path}\n"
            "为避免误删或重复计费，--sync 不会自动接管已有 collection。\n"
            "请先运行：\n"
            f"  python scripts/build_index.py --sync --init-manifest "
            f"--md-dir <同一批目录> --collection {name}\n"
            "该命令只生成清单，不修改 Chroma；确认后再运行 --sync。\n"
            "或使用全量建库重建 collection。"
        )

    manifest = load_manifest(path)
    existing = dict(manifest.get("documents") or {})
    embed_model = (
        getattr(embedder, "model", config.EMBED_MODEL)
        if embedder is not None
        else config.EMBED_MODEL
    )
    if not manifest.get("documents"):
        manifest = _new_manifest(name, embed_model)
        existing = {}
    manifest["collection"] = name
    manifest["embed_model"] = embed_model

    incoming = {document.doc_name: document for document in documents}
    added: list[Document] = []
    updated: list[Document] = []
    unchanged = 0
    for doc_name, document in incoming.items():
        entry = existing.get(doc_name)
        has_chunks = bool(entry and int(entry.get("chunk_count", 0)) > 0)
        if (
            has_chunks
            and entry.get("doc_hash") == _doc_hash(document.text)
            and entry.get("embed_model", embed_model) == embed_model
        ):
            unchanged += 1
            continue
        if has_chunks:
            updated.append(document)
        else:
            added.append(document)

    deleted: list[str] = []
    if delete_missing:
        deleted = [doc_name for doc_name in existing if doc_name not in incoming]

    changed_documents = [doc.doc_name for doc in added + updated] + deleted
    details: list[DocumentSyncResult] = []

    if dry_run:
        planned_chunks = 0
        for document in added + updated:
            chunks = _split_for_sync(document)
            planned_chunks += len(chunks)
            details.append(
                DocumentSyncResult(
                    doc_name=document.doc_name,
                    action="would_add" if document in added else "would_update",
                    chunk_count=len(chunks),
                    embedded_chunks=0,
                )
            )
        for doc_name in deleted:
            details.append(
                DocumentSyncResult(
                    doc_name=doc_name,
                    action="would_delete",
                    chunk_count=int(existing.get(doc_name, {}).get("chunk_count", 0)),
                    embedded_chunks=0,
                )
            )
        return SyncStats(
            collection=name,
            added=len(added),
            updated=len(updated),
            deleted=len(deleted),
            unchanged=unchanged,
            embedded_chunks=0,
            collection_count=int(collection.count()),
            duration_sec=time.perf_counter() - started,
            dry_run=True,
            changed_documents=changed_documents,
            details=details,
        )

    embedded_chunks = 0
    if added or updated:
        embedder = embedder or Embedder()
        embed_model = embedder.model
        manifest["embed_model"] = embed_model

    for document in added + updated:
        action = "updated" if document in updated else "added"
        chunks = _split_for_sync(document)
        # 关键顺序：先完成切分 + Embedding，确认成功后才删除旧块。
        vectors = _embed_chunks(embedder, chunks)
        collection.delete(where={"doc_name": document.doc_name})
        _add_chunks(collection, chunks, vectors)
        manifest["documents"][document.doc_name] = _manifest_entry(
            document, chunks, embed_model
        )
        save_manifest(manifest, path)
        _invalidate_bm25(name)
        embedded_chunks += len(chunks)
        details.append(
            DocumentSyncResult(
                doc_name=document.doc_name,
                action=action,
                chunk_count=len(chunks),
                embedded_chunks=len(chunks),
            )
        )

    for doc_name in deleted:
        old_count = int(existing.get(doc_name, {}).get("chunk_count", 0))
        collection.delete(where={"doc_name": doc_name})
        manifest["documents"].pop(doc_name, None)
        save_manifest(manifest, path)
        _invalidate_bm25(name)
        details.append(
            DocumentSyncResult(
                doc_name=doc_name,
                action="deleted",
                chunk_count=old_count,
                embedded_chunks=0,
            )
        )

    if changed_documents:
        save_manifest(manifest, path)

    return SyncStats(
        collection=name,
        added=len(added),
        updated=len(updated),
        deleted=len(deleted),
        unchanged=unchanged,
        embedded_chunks=embedded_chunks,
        collection_count=int(collection.count()),
        duration_sec=time.perf_counter() - started,
        dry_run=False,
        changed_documents=changed_documents,
        details=details,
    )


def upsert_single_document(
    collection_name: str,
    doc_name: str,
    text: str,
    *,
    source_file: str | None = None,
    metadata: dict | None = None,
    embedder: Embedder | None = None,
    client=None,
    manifest_file: str | Path | None = None,
) -> DocumentSyncResult:
    """单文档新增/更新：先切分+Embedding，再替换旧块并刷新 manifest。"""

    normalized = _normalize_text(text)
    if not normalized.strip():
        raise ValueError("文档内容为空。")

    name = collection_name
    client = client or open_chroma_client()
    collection = _get_or_create_collection(client, name)
    path = (
        Path(manifest_file)
        if manifest_file
        else manifest_path(name)
    )
    embed_model = (
        getattr(embedder, "model", config.EMBED_MODEL)
        if embedder is not None
        else config.EMBED_MODEL
    )
    if not path.is_file() and int(collection.count()) > 0:
        manifest = _adopt_existing_collection(
            name, collection, path, embed_model=embed_model
        )
    else:
        manifest = load_manifest(path)
    if not manifest.get("documents"):
        manifest = _new_manifest(name, embed_model)

    existing = manifest["documents"].get(doc_name)
    digest = _doc_hash(normalized)
    if (
        existing
        and int(existing.get("chunk_count", 0)) > 0
        and existing.get("doc_hash") == digest
        and existing.get("embed_model", embed_model) == embed_model
    ):
        return DocumentSyncResult(
            doc_name=doc_name,
            action="unchanged",
            chunk_count=int(existing.get("chunk_count", 0)),
            embedded_chunks=0,
        )

    source = source_file or f"{doc_name}.md"
    doc_metadata = extract_metadata(doc_name, normalized)
    if metadata:
        doc_metadata.update(metadata)
    doc_metadata["doc_name"] = doc_name
    doc_metadata["source_file"] = source
    document = Document(
        doc_name=doc_name,
        source_file=source,
        text=normalized,
        metadata=doc_metadata,
    )
    chunks = _split_for_sync(document)
    embedder = embedder or Embedder()
    vectors = _embed_chunks(embedder, chunks)

    collection.delete(where={"doc_name": doc_name})
    _add_chunks(collection, chunks, vectors)

    manifest["collection"] = name
    manifest["embed_model"] = embedder.model
    manifest["documents"][doc_name] = _manifest_entry(
        document, chunks, embedder.model
    )
    save_manifest(manifest, path)
    _invalidate_bm25(name)
    return DocumentSyncResult(
        doc_name=doc_name,
        action=(
            "updated"
            if existing and int(existing.get("chunk_count", 0)) > 0
            else "added"
        ),
        chunk_count=len(chunks),
        embedded_chunks=len(chunks),
    )


def delete_document(
    collection_name: str,
    doc_name: str,
    *,
    client=None,
    manifest_file: str | Path | None = None,
) -> DocumentSyncResult:
    """删除单文档全部 chunks，并同步移除 manifest 条目。"""

    name = collection_name
    client = client or open_chroma_client()
    try:
        collection = client.get_collection(name)
    except Exception:
        collection = None

    old_count = 0
    if collection is not None:
        old_count = len(
            collection.get(where={"doc_name": doc_name}, include=[])["ids"]
        )
        collection.delete(where={"doc_name": doc_name})

    path = (
        Path(manifest_file)
        if manifest_file
        else manifest_path(name)
    )
    if path.is_file():
        manifest = load_manifest(path)
        manifest["documents"].pop(doc_name, None)
        save_manifest(manifest, path)

    _invalidate_bm25(name)
    return DocumentSyncResult(
        doc_name=doc_name,
        action="deleted",
        chunk_count=old_count,
        embedded_chunks=0,
    )
