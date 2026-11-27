# -*- coding: utf-8 -*-
"""硅基流动 BAAI/bge-reranker-v2-m3 精排客户端。

仅使用标准库 urllib，避免引入额外依赖；异常/超时由调用方降级为 RRF 排序。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from steelrag import config


class RerankError(RuntimeError):
    pass


class Reranker:
    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.model = model or config.RERANK_MODEL
        self.api_key = api_key or config.get_env("SILICONFLOW_API_KEY")
        self.url = url or config.RERANK_URL
        self.timeout = config.RERANK_TIMEOUT_SEC if timeout is None else float(timeout)
        self.max_retries = (
            config.RERANK_MAX_RETRIES if max_retries is None else int(max_retries)
        )

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.url)

    def _request(self, query: str, documents: list[str]) -> dict:
        if not self.available:
            raise RerankError("缺少 SILICONFLOW_API_KEY 或 RERANK_URL")

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def rerank(self, query: str, documents: list[str]) -> list[float]:
        """返回与 documents 等长的 relevance_score 列表。"""

        if not documents:
            return []

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                data = self._request(query, documents)
                results = data.get("results") or data.get("data") or []
                if not results:
                    raise RerankError(f"Rerank 返回空 results: {data}")
                scores = [0.0] * len(documents)
                for item in results:
                    index = int(item.get("index", -1))
                    if 0 <= index < len(scores):
                        value = item.get("relevance_score", item.get("score", 0.0))
                        scores[index] = float(value)
                return scores
            except Exception as exc:  # noqa: BLE001 - 统一降级
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = 1.0 * (2 ** attempt)
                print(
                    f"[WARN] Rerank 请求失败（{type(exc).__name__}），"
                    f"{delay:.1f}s 后重试 {attempt + 1}/{self.max_retries}：{exc}"
                )
                time.sleep(delay)

        raise RerankError(f"Rerank 失败：{type(last_error).__name__}: {last_error}")
