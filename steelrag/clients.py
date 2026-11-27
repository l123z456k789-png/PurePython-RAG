# -*- coding: utf-8 -*-
"""外部 API 客户端工厂。

- 硅基流动：OpenAI 兼容接口，用于 BAAI/bge-m3 Embedding。
- DeepSeek：OpenAI 兼容接口，用于 deepseek-chat 问答。

客户端采用懒加载，只有真正调用阶段三/建库时才会读取对应 Key。
"""

from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from steelrag import config


@lru_cache(maxsize=1)
def get_siliconflow_client() -> OpenAI:
    return OpenAI(
        api_key=config.require_env("SILICONFLOW_API_KEY"),
        base_url=config.SILICONFLOW_BASE_URL,
        timeout=config.EMBED_TIMEOUT_SEC,
        # 重试由 Embedder 自己控制，便于按批次降级并打印日志。
        max_retries=0,
    )


@lru_cache(maxsize=1)
def get_deepseek_client() -> OpenAI:
    return OpenAI(
        api_key=config.require_env("DEEPSEEK_API_KEY"),
        base_url=config.DEEPSEEK_BASE_URL,
        timeout=config.CHAT_TIMEOUT_SEC,
        max_retries=0,
    )
