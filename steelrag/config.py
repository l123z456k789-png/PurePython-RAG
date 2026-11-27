# -*- coding: utf-8 -*-
"""SteelRAG 全局配置。

所有可调参数集中在此处，避免散落在各模块中。API Key 只从 .env 读取，
不会写入日志或终端输出。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# .env 只做一次加载；不覆盖已经存在的系统环境变量。
load_dotenv(dotenv_path=ENV_FILE, override=False)

# ===== 路径 =====
DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdf"
RAW_MD_DIR = DATA_DIR / "raw_md"
QUARANTINE_MD_DIR = DATA_DIR / "quarantine_md"
CHROMA_DIR = DATA_DIR / "chroma"
REPORT_DIR = DATA_DIR / "reports"
UPLOAD_DIR = DATA_DIR / "uploads"

# ===== Chroma =====
COLLECTION_NAME = "steel_docs"
HNSW_SPACE = "cosine"

# ===== Embedding（硅基流动 BAAI/bge-m3）=====
SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024
EMBED_BATCH_SIZE = 16
EMBED_MAX_RETRIES = 5
EMBED_TIMEOUT_SEC = 90.0
EMBED_BACKOFF_BASE_SEC = 1.5

# ===== Chat（DeepSeek）=====
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
CHAT_MODEL = "deepseek-chat"
CHAT_TEMPERATURE = 0.0
CHAT_MAX_TOKENS = 1200
CHAT_TIMEOUT_SEC = 120.0

# DeepSeek 官方参考单价（人民币 / 百万 tokens）。
# 以 deepseek-chat 缓存未命中的输入价与输出价估算，实际账单以官方为准。
DEEPSEEK_INPUT_PRICE_CNY_PER_MTOK = 2.0
DEEPSEEK_OUTPUT_PRICE_CNY_PER_MTOK = 3.0
DEEPSEEK_CACHED_INPUT_PRICE_CNY_PER_MTOK = 0.2

# ===== 检索与门控 =====
TOP_K = 5

# V1 基线阈值（保留用于对照复现）。
V1_SIMILARITY_THRESHOLD = 0.45

# V2 Tier-1：向量粗召回最高相似度阈值。
# 依据 V1 基线：库内最低 0.6400，库外最高 0.5697。
SIMILARITY_THRESHOLD = 0.60

# V2 Tier-2：精排 Top-1 置信度阈值（初始值，按 retrieval-only 实测校准）。
RERANK_THRESHOLD = 0.15

# ===== V2 混合检索 =====
VECTOR_RECALL_K = 25
BM25_RECALL_K = 25
FUSION_TOP_N = 20
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

# 跨文档防霸榜：仅在未锁定单一标准号、top_k >= 5 时启用。
MAX_PER_DOC = 3
DIVERSITY_MIN_RERANK = 0.35

# ===== 硅基流动 Rerank =====
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_URL = "https://api.siliconflow.cn/v1/rerank"
RERANK_TIMEOUT_SEC = 20.0
RERANK_MAX_RETRIES = 2

# ===== Prompt 上下文预算 =====
# 单块预算必须 >= CHUNK_MAX_CHARS，避免合法表格块在送 LLM 前被腰斩。
MAX_CHUNK_CONTEXT_CHARS = 3200
MAX_TOTAL_CONTEXT_CHARS = 18000

# ===== 切分 =====
CHUNK_TARGET_CHARS = 900
CHUNK_MAX_CHARS = 3000
CHUNK_MIN_CHARS = 100
CHUNK_OVERLAP_CHARS = 120
MAX_CHUNKS = 8000

# 表格切分时，给单个子块预留的表头/表题空间。
TABLE_CAPTION_MAX_LINES = 5


def get_env(name: str, default: str = "") -> str:
    value = os.getenv(name, default)
    return value.strip() if isinstance(value, str) else default


def require_env(name: str) -> str:
    value = get_env(name)
    if not value:
        raise RuntimeError(
            f"缺少环境变量 {name}。请检查 {ENV_FILE}（可参考 .env.example）。"
        )
    if "xxxx" in value.lower():
        raise RuntimeError(f"环境变量 {name} 仍是示例占位值，请填入真实 Key。")
    return value


def ensure_data_dirs() -> None:
    for directory in (DATA_DIR, RAW_MD_DIR, CHROMA_DIR, REPORT_DIR, UPLOAD_DIR):
        directory.mkdir(parents=True, exist_ok=True)
