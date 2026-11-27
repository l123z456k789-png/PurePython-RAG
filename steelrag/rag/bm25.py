# -*- coding: utf-8 -*-
"""轻量纯 Python BM25 索引。

- 首次检索时从 Chroma collection 懒加载 documents/metadatas。
- 按 collection + 条数缓存，避免评测过程中重复构建。
- 分词规则：
  * 英文/数字/符号组合整体保留（如 06Cr19Ni10、Rp0.2、PT.A、GB/T708-2026）；
  * 中文提取单字 + 相邻双字；
  * 希腊字母（如 β）按技术 token 保留。
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from typing import Iterable, Sequence

from steelrag import config

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_TECH_RE = re.compile(
    r"[0-9a-z\u0370-\u03ff]+(?:[./_%+\-][0-9a-z\u0370-\u03ff]+)*"
)

# 仅过滤高频功能字，保留“钢/轧/板/辊/酸”等业务单字。
_CN_STOP_CHARS = set(
    "的了在是和与及对为有中上下等请哪些什么多少如何分别以及用之于这那个我们能会要需"
    "从到把被让使由其此该各种最更很不无未非即或且而但也都还就只已将正着过得"
)

_CACHE_LOCK = threading.Lock()
# key = (collection_name, count, content_fingerprint)
_CACHE: dict[tuple[str, int, str], "BM25Index"] = {}


def _collection_fingerprint(collection) -> str:
    """基于全部 chunk_id 的内容指纹，识别同条数替换文档。"""

    data = collection.get(include=[])
    ids = data.get("ids") or []
    digest = hashlib.sha1()
    for chunk_id in sorted(str(item) for item in ids):
        digest.update(chunk_id.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def invalidate_bm25_cache(collection_name: str | None = None) -> None:
    """写入/删除/同步后强制失效内存 BM25 缓存。"""

    with _CACHE_LOCK:
        if collection_name is None:
            _CACHE.clear()
            return
        for key in [item for item in _CACHE if item[0] == collection_name]:
            _CACHE.pop(key, None)


def canonical_standard(text: str) -> str:
    """标准号规范化，用于元数据别名匹配（不用于展示）。"""

    value = unicodedata.normalize("NFKC", str(text)).upper()
    value = re.sub(r"\s+", "", value)
    for char in "—–－−～~":
        value = value.replace(char, "-")
    value = value.replace("／", "/")
    value = value.replace("Y/BT", "YB/T")
    return value


def tokenize(text: str) -> list[str]:
    """钢铁语料轻量分词：技术 token + 中文 unigram/bigram。"""

    value = str(text).lower()
    tokens: list[str] = []

    for run in _CJK_RE.findall(value):
        for char in run:
            if char not in _CN_STOP_CHARS:
                tokens.append(char)
        for index in range(len(run) - 1):
            tokens.append(run[index : index + 2])

    for token in _TECH_RE.findall(value):
        if token:
            tokens.append(token)

    return tokens


class BM25Index:
    """内存倒排 BM25 索引。"""

    def __init__(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        metadatas: Sequence[dict],
        *,
        k1: float | None = None,
        b: float | None = None,
    ) -> None:
        self.ids = [str(item) for item in ids]
        self.texts = [str(item or "") for item in texts]
        self.metadatas = [dict(item or {}) for item in metadatas]
        self.k1 = config.BM25_K1 if k1 is None else float(k1)
        self.b = config.BM25_B if b is None else float(b)

        self.index = {chunk_id: idx for idx, chunk_id in enumerate(self.ids)}
        self.doc_tokens: list[list[str]] = []
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter[str] = Counter()
        self.standard_to_ids: dict[str, set[str]] = defaultdict(set)
        self.standard_alias: dict[str, str] = {}
        self.standard_families: dict[str, dict[int, str]] = defaultdict(dict)
        self.line_groups: dict[tuple[str, int, int], list[str]] = defaultdict(list)

        started = time.perf_counter()
        for idx, (chunk_id, text, meta) in enumerate(
            zip(self.ids, self.texts, self.metadatas)
        ):
            searchable = (
                f"{meta.get('doc_name', '')} {meta.get('heading_path', '')} {text}"
            )
            tokens = tokenize(searchable)
            self.doc_tokens.append(tokens)
            self.doc_len.append(len(tokens))
            tf = Counter(tokens)
            for term, count in tf.items():
                self.df[term] += 1
                self.postings[term].append((idx, count))

            standard_no = str(meta.get("standard_no", "")).strip()
            if standard_no:
                self.standard_to_ids[standard_no].add(chunk_id)
                self.standard_alias.setdefault(
                    canonical_standard(standard_no), standard_no
                )
                parsed = re.match(
                    r"^(?P<family>.+?)[\s-]+(?P<year>(?:19|20)\d{2})$",
                    standard_no,
                )
                if parsed:
                    family = parsed.group("family").strip()
                    self.standard_families[family][int(parsed.group("year"))] = (
                        standard_no
                    )
            line_key = (
                str(meta.get("doc_name", "")),
                int(meta.get("start_line", 0) or 0),
                int(meta.get("end_line", 0) or 0),
            )
            self.line_groups[line_key].append(chunk_id)

        self.n_docs = len(self.ids)
        self.avgdl = (
            sum(self.doc_len) / self.n_docs if self.n_docs else 1.0
        ) or 1.0
        self.build_ms = (time.perf_counter() - started) * 1000

    @classmethod
    def get(
        cls,
        collection_name: str,
        collection,
        *,
        fingerprint: str | None = None,
    ) -> "BM25Index":
        """按 collection + 内容指纹懒加载并缓存。

        只比较条数会在“同条数替换文档”时命中脏索引；这里额外哈希全部
        chunk_id。显式写入路径还会调用 ``invalidate_bm25_cache`` 立即失效。
        """

        count = int(collection.count())
        fingerprint = fingerprint or _collection_fingerprint(collection)
        key = (collection_name, count, fingerprint)
        cached = _CACHE.get(key)
        if cached is not None:
            return cached

        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                return cached
            data = collection.get(include=["documents", "metadatas"])
            index = cls(
                ids=data.get("ids") or [],
                texts=data.get("documents") or [],
                metadatas=data.get("metadatas") or [],
            )
            # 只保留当前 collection 的缓存，避免多批次评测时内存膨胀。
            for old_key in [item for item in _CACHE if item[0] == collection_name]:
                _CACHE.pop(old_key, None)
            _CACHE[key] = index
            return index

    def resolve_standard(self, standard_no: str) -> str:
        """把用户输入的标准号解析为 metadata 中的实际值。"""

        if standard_no in self.standard_to_ids:
            return standard_no
        return self.standard_alias.get(canonical_standard(standard_no), standard_no)

    def ids_for_standard(self, standard_no: str) -> set[str]:
        actual = self.resolve_standard(standard_no)
        return set(self.standard_to_ids.get(actual, set()))

    def family_versions(self, standard_no: str) -> list[tuple[int, str]]:
        """返回同一标准族的全部版本 [(year, standard_no)]，按年份升序。"""

        parsed = re.match(
            r"^(?P<family>.+?)[\s-]+(?P<year>(?:19|20)\d{2})$",
            str(standard_no).strip(),
        )
        if not parsed:
            return []
        family = parsed.group("family").strip()
        versions = self.standard_families.get(family) or {}
        return sorted(versions.items())

    def latest_in_family(self, standard_no: str) -> str | None:
        versions = self.family_versions(standard_no)
        return versions[-1][1] if versions else None

    def siblings(self, chunk_id: str) -> list[tuple[str, str, dict]]:
        """返回同一文档、同一行号范围内的其他分块（表格拆分续块）。"""

        idx = self.index.get(chunk_id)
        if idx is None:
            return []
        meta = self.metadatas[idx]
        key = (
            str(meta.get("doc_name", "")),
            int(meta.get("start_line", 0) or 0),
            int(meta.get("end_line", 0) or 0),
        )
        results: list[tuple[str, str, dict]] = []
        for sibling_id in self.line_groups.get(key, []):
            if sibling_id == chunk_id:
                continue
            sibling_idx = self.index[sibling_id]
            results.append(
                (
                    sibling_id,
                    self.texts[sibling_idx],
                    self.metadatas[sibling_idx],
                )
            )
        return results

    def search(
        self,
        query: str,
        top_n: int = 25,
        *,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """返回 [(chunk_id, bm25_score)]，按分数降序。"""

        if top_n <= 0 or not self.n_docs:
            return []
        if allowed_ids is not None and not allowed_ids:
            return []

        query_tf = Counter(tokenize(query))
        if not query_tf:
            return []

        scores = [0.0] * self.n_docs
        for term, query_count in query_tf.items():
            postings = self.postings.get(term)
            if not postings:
                continue
            df = self.df.get(term, 0)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for doc_idx, tf in postings:
                chunk_id = self.ids[doc_idx]
                if allowed_ids is not None and chunk_id not in allowed_ids:
                    continue
                dl = self.doc_len[doc_idx]
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * dl / self.avgdl
                )
                if denominator <= 0:
                    continue
                scores[doc_idx] += (
                    idf * query_count * (tf * (self.k1 + 1.0)) / denominator
                )

        ranked = [
            (self.ids[idx], score)
            for idx, score in enumerate(scores)
            if score > 0
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_n]

    def record(self, chunk_id: str) -> tuple[str, dict]:
        idx = self.index[chunk_id]
        return self.texts[idx], self.metadatas[idx]
