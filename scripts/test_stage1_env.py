#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SteelRAG 阶段一环境自检。

依次验证三件事：
1. 硅基流动 BAAI/bge-m3 嵌入接口是否可用（维度必须为 1024）。
2. DeepSeek deepseek-chat 对话接口是否可用，并打印 token 用量。
3. 本地 ChromaDB PersistentClient 是否能完成写入、查询、删除。

用法：
    python scripts/test_stage1_env.py

退出码：
    0 = 配置与三项检查全部通过
    1 = 至少一项失败
"""

from __future__ import annotations

import gc
import os
import platform
import shutil
import sys
import time
import uuid
from pathlib import Path

# 统一 UTF-8 输出，避免 Windows 管道/重定向时中文乱码。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024
EMBED_TEST_TEXT = "Q355B热轧钢板屈服强度标准"

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
CHAT_MODEL = "deepseek-chat"

CHROMA_SMOKE_DIR = PROJECT_ROOT / ".tmp" / "chroma_stage1_smoke"

LINE = "=" * 66

try:
    from dotenv import load_dotenv
except ImportError:
    print("[FAIL] 缺少 python-dotenv。")
    print("       请先激活虚拟环境并执行: pip install -r requirements.txt")
    raise SystemExit(1)

try:
    import openai
    from openai import (
        APIConnectionError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        OpenAI,
        PermissionDeniedError,
        RateLimitError,
    )
except ImportError:
    print("[FAIL] 缺少 openai。")
    print("       请先激活虚拟环境并执行: pip install -r requirements.txt")
    raise SystemExit(1)

# 从项目根目录的 .env 读取，避免受当前工作目录影响。
try:
    load_dotenv(dotenv_path=ENV_FILE, override=False)
except Exception as exc:
    print(f"[FAIL] 读取 .env 失败: {type(exc).__name__}: {exc}")
    print("       请确认 .env 是 UTF-8 编码的普通文件，且没有明显语法错误。")
    raise SystemExit(1)


def section(title: str) -> None:
    print(f"\n{LINE}\n{title}\n{LINE}")


def mark(ok: bool, message: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {message}")


def explain_api_error(provider: str, exc: Exception) -> None:
    """把常见 API 异常翻译成可执行的排查提示。"""
    status = getattr(exc, "status_code", None)
    print(f"[FAIL] {provider} 请求失败: {type(exc).__name__}: {exc}")

    if status == 402:
        print("  排查: 账户余额不足（DeepSeek 常见 402），请充值后重试。")
    elif isinstance(exc, AuthenticationError) or status == 401:
        print("  排查: API Key 错误或已失效。检查 .env 是否有多余空格/引号，Key 是否完整。")
    elif isinstance(exc, PermissionDeniedError) or status == 403:
        print("  排查: Key 无权访问该模型/接口。检查模型权限、实名认证或账户状态。")
    elif isinstance(exc, RateLimitError) or status == 429:
        print("  排查: 触发限流或并发上限。稍后重试，或降低批量大小。")
    elif isinstance(exc, APITimeoutError):
        print("  排查: 请求超时。检查网络/代理，或适当调大 timeout。")
    elif isinstance(exc, APIConnectionError):
        print("  排查: 无法建立连接。检查 base_url、DNS、防火墙；")
        print("        若开启了系统代理/VPN，可尝试设置 NO_PROXY=api.siliconflow.cn,api.deepseek.com。")
        print("        若报 SSL 证书错误，检查系统时间、代理证书或公司网络拦截。")
    elif isinstance(exc, BadRequestError):
        print("  排查: 请求参数或模型名不被接受。确认 base_url 与 model 是否属于同一供应商。")
    elif status is not None and status >= 500:
        print("  排查: 供应商服务端异常，稍后重试。")
    else:
        print("  排查: 检查网络、base_url、模型名与账户状态。")


def check_config() -> bool:
    section("0. 配置检查（前置条件）")
    ok = True

    print(f"Python : {platform.python_version()}  ({sys.executable})")
    if sys.version_info < (3, 10):
        mark(False, "需要 Python 3.10+")
        ok = False
    else:
        mark(True, "Python 版本满足 3.10+")

    print(f".env   : {ENV_FILE}")
    if ENV_FILE.exists():
        mark(True, ".env 文件存在")
    else:
        mark(False, ".env 文件不存在")
        print("  修复: PowerShell 执行 Copy-Item .env.example .env；macOS/Linux 执行 cp .env.example .env")
        ok = False

    for name in ("SILICONFLOW_API_KEY", "DEEPSEEK_API_KEY"):
        value = os.getenv(name, "").strip()
        if not value:
            mark(False, f"未读取到 {name}（请写入 .env）")
            ok = False
        elif "xxxx" in value.lower() or value.startswith("<"):
            mark(False, f"{name} 仍是示例占位值")
            ok = False
        else:
            mark(True, f"{name} 已读取（长度 {len(value)}，不显示内容）")

    print(f"openai : {openai.__version__}")
    return ok


def check_embedding() -> bool:
    section("1/3 硅基流动 BAAI/bge-m3 连通性检查")
    api_key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not api_key:
        mark(False, "缺少 SILICONFLOW_API_KEY，跳过请求")
        return False

    print(f"base_url: {SILICONFLOW_BASE_URL}")
    print(f"model   : {EMBED_MODEL}")
    print(f"输入    : {EMBED_TEST_TEXT}")

    client = OpenAI(
        api_key=api_key,
        base_url=SILICONFLOW_BASE_URL,
        timeout=60.0,
        max_retries=1,
    )

    started = time.perf_counter()
    try:
        response = client.embeddings.create(
            model=EMBED_MODEL,
            input=[EMBED_TEST_TEXT],
            encoding_format="float",
        )
    except Exception as exc:
        explain_api_error("硅基流动 Embedding", exc)
        return False
    elapsed_ms = (time.perf_counter() - started) * 1000

    if not response.data:
        mark(False, "接口返回了空 data")
        return False

    vector = response.data[0].embedding
    if vector is None:
        mark(False, "接口返回的 embedding 为 None")
        return False
    if isinstance(vector, str):
        mark(False, "返回的是 base64 字符串，而不是 float 列表")
        return False

    vector = list(vector)
    dimension = len(vector)
    print(f"返回维度: {dimension}")
    print(f"前 5 维 : [{', '.join(f'{x:+.6f}' for x in vector[:5])}]")
    print(f"耗时    : {elapsed_ms:.1f} ms")

    if dimension != EMBED_DIM:
        mark(False, f"维度应为 {EMBED_DIM}，实际为 {dimension}。请确认模型名未被替换。")
        return False

    mark(True, f"Embedding 接口可用，维度 {dimension}，耗时 {elapsed_ms:.1f} ms")
    return True


def check_chat() -> bool:
    section("2/3 DeepSeek deepseek-chat 连通性检查")
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        mark(False, "缺少 DEEPSEEK_API_KEY，跳过请求")
        return False

    print(f"base_url: {DEEPSEEK_BASE_URL}")
    print(f"model   : {CHAT_MODEL}")

    client = OpenAI(
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        timeout=60.0,
        max_retries=1,
    )

    messages = [
        {"role": "system", "content": "你是钢铁材料领域的连通性测试助手，只回复一句简短中文。"},
        {"role": "user", "content": "请确认你已连通，并在回复中包含 Q355B。"},
    ]

    started = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            temperature=0,
            max_tokens=64,
        )
    except Exception as exc:
        explain_api_error("DeepSeek Chat", exc)
        return False
    elapsed_ms = (time.perf_counter() - started) * 1000

    if not response.choices:
        mark(False, "接口返回了空 choices")
        return False

    content = (response.choices[0].message.content or "").strip()
    usage = response.usage
    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
    total_tokens = getattr(usage, "total_tokens", None) if usage else None

    print(f"回复    : {content or '<空>'}")
    print(f"tokens  : prompt={prompt_tokens} / completion={completion_tokens} / total={total_tokens}")
    print(f"耗时    : {elapsed_ms:.1f} ms")

    if not content:
        mark(False, "模型返回空内容")
        return False

    mark(True, f"Chat 接口可用，耗时 {elapsed_ms:.1f} ms")
    return True


def check_chroma() -> bool:
    section("3/3 本地 ChromaDB PersistentClient 冒烟测试")
    try:
        import chromadb
        from chromadb.config import Settings
    except Exception as exc:
        mark(False, f"无法导入 chromadb: {type(exc).__name__}: {exc}")
        print("  修复: 确认已激活 .venv，并执行 pip install -r requirements.txt")
        return False

    print(f"chromadb: {getattr(chromadb, '__version__', 'unknown')}")
    print(f"持久化目录: {CHROMA_SMOKE_DIR}")

    shutil.rmtree(CHROMA_SMOKE_DIR, ignore_errors=True)
    CHROMA_SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    collection_name = f"stage1_smoke_{uuid.uuid4().hex[:8]}"
    client = None
    collection = None

    try:
        client = chromadb.PersistentClient(
            path=str(CHROMA_SMOKE_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        print(f"heartbeat: {client.heartbeat()}")

        def query_top1(col) -> tuple[str, str, float]:
            result = col.query(
                query_embeddings=[[0.0, 1.0, 0.0, 0.0]],
                n_results=1,
                include=["documents", "distances", "metadatas"],
            )
            return (
                result["ids"][0][0],
                result["documents"][0][0],
                result["distances"][0][0],
            )

        collection = client.get_or_create_collection(name=collection_name)
        collection.add(
            ids=["doc_a", "doc_b", "doc_c"],
            documents=[
                "Q355B 热轧钢板，屈服强度不小于 355 MPa。",
                "Q235B 热轧钢板，屈服强度不小于 235 MPa。",
                "45 号钢，主要用于机械结构件。",
            ],
            embeddings=[
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            metadatas=[
                {"source": "smoke_a"},
                {"source": "smoke_b"},
                {"source": "smoke_c"},
            ],
        )
        count = collection.count()
        print(f"写入条数: {count}")
        if count != 3:
            mark(False, f"写入条数异常：期望 3，实际 {count}")
            return False

        top_id, top_document, top_distance = query_top1(collection)
        print(f"Top-1   : {top_id} | distance={top_distance:.6f}")
        print(f"文档    : {top_document}")
        if top_id != "doc_b":
            mark(False, f"检索结果异常：期望 doc_b，实际 {top_id}")
            return False

        # 关闭并重开客户端，验证数据确实落盘（阶段二/三会跨进程使用）。
        collection = None
        client = None
        gc.collect()
        try:
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass

        client = chromadb.PersistentClient(
            path=str(CHROMA_SMOKE_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        collection = client.get_collection(name=collection_name)
        reopened_count = collection.count()
        print(f"重开后读取条数: {reopened_count}")
        if reopened_count != 3:
            mark(False, f"重开后条数异常：期望 3，实际 {reopened_count}")
            return False

        top_id, top_document, top_distance = query_top1(collection)
        print(f"重开 Top-1: {top_id} | distance={top_distance:.6f}")
        if top_id != "doc_b":
            mark(False, f"重开后检索异常：期望 doc_b，实际 {top_id}")
            return False

        client.delete_collection(collection_name)
        collection = None
        print(f"清理    : collection {collection_name} 已删除")

        mark(True, "ChromaDB 写入、跨客户端重开读取、collection 删除均正常")
        return True
    except Exception as exc:
        mark(False, f"ChromaDB 冒烟测试失败: {type(exc).__name__}: {exc}")
        print("  排查: 检查 .tmp 目录权限、杀毒软件锁定、Python 版本与 chromadb 版本是否匹配。")
        print("        如提示 DLL/native 错误，尝试升级 pip 与 chromadb，或换用 Python 3.11。")
        return False
    finally:
        try:
            if client is not None and collection is not None:
                client.delete_collection(collection_name)
        except Exception:
            pass
        try:
            del collection
        except Exception:
            pass
        try:
            del client
        except Exception:
            pass
        gc.collect()
        try:
            # 仅用于冒烟测试：释放 Chroma 的系统客户端缓存，便于删除临时目录。
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        gc.collect()
        shutil.rmtree(CHROMA_SMOKE_DIR, ignore_errors=True)
        if CHROMA_SMOKE_DIR.exists():
            print(f"[INFO] 临时目录仍被系统占用，下次运行会自动清理: {CHROMA_SMOKE_DIR}")


def main() -> int:
    print(LINE)
    print("SteelRAG 阶段一环境自检")
    print(LINE)
    print(f"项目根目录: {PROJECT_ROOT}")

    config_ok = check_config()

    checks = [
        ("硅基流动 bge-m3", check_embedding),
        ("DeepSeek deepseek-chat", check_chat),
        ("ChromaDB PersistentClient", check_chroma),
    ]
    results: list[tuple[str, bool]] = []
    for name, check in checks:
        try:
            results.append((name, check()))
        except KeyboardInterrupt:
            print("\n[FAIL] 用户中断")
            return 1
        except Exception as exc:
            print(f"[FAIL] {name} 出现未捕获异常: {type(exc).__name__}: {exc}")
            results.append((name, False))

    section("自检汇总")
    mark(config_ok, "前置配置（Python/.env/API Key）")
    for name, ok in results:
        mark(ok, name)
    passed = sum(1 for _, ok in results if ok)

    print(f"\n三项核心检查: {passed}/{len(results)}")
    if config_ok and passed == len(results):
        print("\n[PASS] 阶段一通过：可以进入阶段二（离线建库）。")
        return 0

    print("\n[FAIL] 阶段一未通过：请按上方提示修复后重新运行。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
