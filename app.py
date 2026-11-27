# -*- coding: utf-8 -*-
"""SteelRAG 轻量 Streamlit Demo。

启动：
    .venv\\Scripts\\streamlit run app.py
或双击 start_demo.bat。

网页端支持：
- V2 混合检索 + Rerank + 双层门控；
- 本次会话临时上传 .md/.txt，与库内文档联合检索；
- 永久写入当前 collection（需二次确认；steel_batch02 会醒目提示）；
- 仅检索模式（不调用 LLM）；
- 分阶段进度条 + st.write_stream 流式回答；
- Rerank 降级黄灯提示。
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from steelrag import config
from steelrag.ingest.embedder import Embedder
from steelrag.ingest.pipeline import upsert_single_document
from steelrag.ingest.splitter import split_document
from steelrag.rag.engine import RAGEngine
from steelrag.rag.temp_index import TemporaryIndex
from steelrag.types import AnswerResult, Document

st.set_page_config(page_title="SteelRAG · 钢铁行业专业文档问答系统", layout="wide")

V2_LABEL = "V2 优化版（混合检索 + Rerank + 双层门控）"
V1_LABEL = "V1 基线版（纯向量 + 0.45 阈值）"

DEMOS = {
    "查牌号参数": "根据 GB/T 3280-2015，06Cr19Ni10 固溶态的 Rp0.2、Rm 和断后伸长率 A 最低要求是多少？",
    "跨版本对比": "对比 GB/T 708-2019 和 GB/T 708-2026，冷轧钢板的适用范围与窄钢带尺寸偏差有哪些主要变化？",
    "工艺专利问答": "2000MPa级热冲压钢酸轧工序激光焊接工艺有哪些核心参数与硬度差要求？",
    "库外越界拒答": "航天用 TC4 钛合金叶片的热等静压工艺参数是多少？",
}


@st.cache_resource(show_spinner=False, max_entries=8)
def _cached_engine(collection: str, v2: bool, top_k: int) -> RAGEngine:
    """按 collection / 版本 / Top-K 缓存引擎，避免重复加载 Chroma 与 BM25。"""
    threshold = config.SIMILARITY_THRESHOLD if v2 else config.V1_SIMILARITY_THRESHOLD
    return RAGEngine(
        top_k=top_k,
        threshold=threshold,
        collection_name=collection,
        v2=v2,
        rerank=True,
        diversity=True,
        rerank_threshold=config.RERANK_THRESHOLD,
    )


def get_engine(collection: str, v2: bool, top_k: int) -> RAGEngine:
    """AppTest / 调试可注入 engine_override，绕过真实 Chroma 与 API。"""
    override = st.session_state.get("engine_override")
    if override is not None:
        return override
    return _cached_engine(collection, v2, top_k)


@st.cache_resource(show_spinner=False, max_entries=2)
def _cached_embedder() -> Embedder:
    return Embedder()


def get_embedder() -> Embedder:
    override = st.session_state.get("embedder_override")
    if override is not None:
        return override
    return _cached_embedder()


def build_temp_index(temp_docs: dict) -> TemporaryIndex | None:
    chunks = []
    embeddings = []
    for item in temp_docs.values():
        chunks.extend(item["chunks"])
        embeddings.extend(item["embeddings"])
    if not chunks:
        return None
    return TemporaryIndex(chunks, embeddings)


def _safe_collection_dir(collection: str) -> str:
    safe = "".join(
        char if (char.isalnum() or char in "-_.") else "_"
        for char in collection
    ).strip("._")
    return safe or "default"


def _upload_document(name: str, text: str) -> Document:
    doc_name = f"[临时上传] {name}"
    return Document(
        doc_name=doc_name,
        source_file=name,
        text=text,
        metadata={
            "doc_name": doc_name,
            "source_file": name,
            "doc_type": "temp_upload",
            "is_temp": True,
        },
    )


def process_uploads(
    files,
    *,
    permanent: bool,
    confirm: bool,
    collection: str,
    embedder: Embedder,
) -> tuple[list[tuple[str, str]], bool]:
    """处理 .md/.txt 上传；默认只挂载到会话内存，勾选永久才写 Chroma。"""

    messages: list[tuple[str, str]] = []
    if not files:
        return [("warning", "请先选择 .md 或 .txt 文件。")], False
    if permanent and not confirm:
        return [("error", "永久入库需要先勾选“确认写入”复选框。")], False

    success = False
    temp_docs = dict(st.session_state.get("temp_docs") or {})
    for uploaded in files:
        name = Path(uploaded.name).name
        suffix = Path(name).suffix.lower()
        if suffix not in (".md", ".txt"):
            messages.append(("warning", f"跳过 {name}：仅支持 .md / .txt。"))
            continue
        try:
            text = uploaded.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            messages.append(("error", f"跳过 {name}：文件不是 UTF-8 编码。"))
            continue
        if not text.strip():
            messages.append(("warning", f"跳过 {name}：空文件。"))
            continue

        try:
            if permanent:
                target_dir = config.UPLOAD_DIR / _safe_collection_dir(collection)
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / name).write_text(text, encoding="utf-8")
                result = upsert_single_document(
                    collection,
                    Path(name).stem,
                    text,
                    source_file=name,
                    metadata={
                        "doc_type": "uploaded",
                        "uploaded_from": "streamlit",
                    },
                    embedder=embedder,
                )
                messages.append(
                    (
                        "success",
                        f"{name}：永久入库完成（{result.action}，"
                        f"{result.chunk_count} chunks）。",
                    )
                )
            else:
                chunks = split_document(_upload_document(name, text))
                if not chunks:
                    raise RuntimeError("切分后没有可用的 chunk")
                vectors = embedder.embed_texts(
                    [chunk.embed_text for chunk in chunks],
                    label=f"临时资料 {name}",
                )
                if len(vectors) != len(chunks):
                    raise RuntimeError(
                        f"向量数量异常：chunks={len(chunks)}，vectors={len(vectors)}"
                    )
                temp_docs[name] = {
                    "name": name,
                    "text": text,
                    "chunks": chunks,
                    "embeddings": vectors,
                }
                messages.append(
                    (
                        "success",
                        f"{name}：已挂载为临时资料（{len(chunks)} chunks，"
                        "仅本次会话）。",
                    )
                )
            success = True
        except Exception as exc:  # noqa: BLE001 - 单个文件失败不阻断其他文件
            messages.append(
                ("error", f"{name}：处理失败 {type(exc).__name__}: {exc}")
            )

    if not permanent:
        st.session_state.temp_docs = temp_docs
        st.session_state.temp_index = build_temp_index(temp_docs)
    return messages, success


def render_status(result: AnswerResult, v2: bool) -> None:
    stage = result.gate.stage
    vector_top = result.gate.vector_top1
    if vector_top is None:
        vector_top = result.gate.top_similarity

    if result.retrieval_only:
        st.info(
            "仅检索模式：已完成检索、精排与门控，未调用 LLM。",
            title="RETRIEVAL-ONLY",
        )
    elif result.grounded:
        st.success(
            f"向量 Top-1 {vector_top:.4f}，证据充分，允许生成。",
            title="PASS / GROUNDED",
        )
    elif stage == "REJECT_VECTOR":
        st.error(
            "已由置信度门控拦截，跳过 LLM 与精排调用"
            "（仅产生一次查询向量化开销）。",
            title=f"{stage} / REFUSED",
        )
    else:
        st.error(
            "已由精排门控拦截，跳过 LLM 调用"
            "（已产生一次查询向量化与精排开销）。",
            title=f"{stage} / REFUSED",
        )

    if result.rerank_fallback:
        st.warning(
            "精排服务异常，已自动降级为 RRF 排序",
            icon=":material/warning:",
        )
        st.caption(f"降级原因：{result.rerank_error or '未知错误'}")

    first, second, third = st.columns(3)
    first.metric("当前模式", "V2" if v2 else "V1")
    second.metric("响应总耗时", f"{result.timings.total_ms:.0f} ms")
    if result.retrieval_only:
        llm_state = "未调用（仅检索）"
    else:
        llm_state = "已调用" if result.grounded else "未调用"
    third.metric("LLM 调用", llm_state)
    st.caption(result.gate.reason)


def render_evidence(result: AnswerResult) -> None:
    with st.expander(f"查看检索证据与打分明细（Top-{len(result.retrieved)}）"):
        if not result.retrieved:
            st.caption("本次没有召回任何片段。")
            return
        for index, chunk in enumerate(result.retrieved, 1):
            temp_badge = " · 临时资料" if chunk.metadata.get("is_temp") else ""
            st.markdown(
                f"**[{index}] {chunk.doc_name}**{temp_badge} · "
                f"L{chunk.start_line}-{chunk.end_line}"
            )
            st.caption(chunk.heading_path)
            vector = (
                f"{chunk.vector_score:.4f}"
                if chunk.vector_score is not None
                else "—"
            )
            bm25 = (
                f"#{chunk.bm25_rank} · {chunk.bm25_score:.3f}"
                if chunk.bm25_rank is not None and chunk.bm25_score is not None
                else "—"
            )
            rrf = f"{chunk.rrf_score:.4f}" if chunk.rrf_score is not None else "—"
            rerank = (
                f"{chunk.rerank_score:.4f}"
                if chunk.rerank_score is not None
                else "—"
            )
            score_vector, score_bm25, score_rrf, score_rerank = st.columns(4)
            score_vector.metric("vector", vector)
            score_bm25.metric("BM25 rank / score", bm25)
            score_rrf.metric("RRF", rrf)
            score_rerank.metric("rerank", rerank)
            preview = " ".join(chunk.text.split())
            st.caption(preview[:400] + ("..." if len(preview) > 400 else ""))
            st.divider()


def run_query(
    question: str,
    *,
    engine: RAGEngine,
    temp_index: TemporaryIndex | None,
    retrieval_only: bool,
    v2: bool,
    signature: tuple,
) -> None:
    if retrieval_only:
        with st.status("正在混合检索（含临时资料）…", expanded=True) as status:
            status.update(label="正在执行门控与精排…")
            result = engine.answer(
                question,
                retrieval_only=True,
                extra_index=temp_index,
            )
            status.update(label="仅检索模式：已取得证据", state="complete")

        render_status(result, v2)
        st.subheader("检索证据")
        st.markdown("**仅检索模式**：未调用 LLM，零生成费用。")
        if not result.grounded:
            st.error(result.answer, title="门控拒答")
        render_evidence(result)
        st.session_state.result = result
        st.session_state.result_sig = signature
        return

    with st.status("正在混合检索（含临时资料）…", expanded=True) as status:
        status.update(label="正在执行门控与精排…")
        try:
            streamed = engine.ask_stream(
                question,
                extra_index=temp_index,
            )
        except Exception:
            status.update(label="生成初始化失败", state="error")
            raise
        result = streamed.result
        if result.rerank_fallback:
            st.warning(
                "精排服务异常，已自动降级为 RRF 排序",
                icon=":material/warning:",
            )
            st.caption(f"降级原因：{result.rerank_error or '未知错误'}")
        if not result.grounded:
            status.update(label="门控拦截：未调用 LLM", state="complete")
            render_status(result, v2)
            st.subheader("回答")
            with st.container(border=True):
                st.markdown(result.answer)
            render_evidence(result)
            st.session_state.result = result
            st.session_state.result_sig = signature
            return
        status.update(label="正在流式生成回答…")

    answer_text = st.write_stream(streamed.text_stream)
    final = streamed.finish()
    status.update(label="回答完成", state="complete")
    render_status(final, v2)
    st.subheader("回答")
    with st.container(border=True):
        st.markdown(final.answer or answer_text or "")
    render_evidence(final)
    st.session_state.result = final
    st.session_state.result_sig = signature


st.session_state.setdefault("question", "")
st.session_state.setdefault("auto_run", False)
st.session_state.setdefault("result", None)
st.session_state.setdefault("result_sig", None)
st.session_state.setdefault("temp_docs", {})
st.session_state.setdefault("temp_index", None)

st.title("SteelRAG · 钢铁行业专业文档问答系统")
st.caption(
    "原生 Python · 混合检索 + Rerank · "
    "双层门控 + 引用约束，显著降低库外幻觉"
)

with st.sidebar:
    st.header("检索配置")
    collection = st.text_input(
        "向量库名称", value="steel_batch02", key="collection"
    )
    mode = st.radio(
        "版本切换", [V2_LABEL, V1_LABEL], index=0, key="mode"
    )
    top_k = st.slider("Top-K", min_value=3, max_value=8, value=5, key="top_k")

    st.divider()
    st.subheader("一键演示")
    for label, demo_question in DEMOS.items():
        if st.button(label, key=f"demo_{label}", width="stretch"):
            st.session_state.question = demo_question
            st.session_state.auto_run = True

    st.divider()
    st.subheader("外挂 / 追加资料")
    st.caption(
        "仅支持 .md / .txt；默认只在本次会话内存中结合，"
        "不改动 Chroma 与硬盘。"
    )
    uploaded_files = st.file_uploader(
        "上传资料",
        type=["md", "txt"],
        accept_multiple_files=True,
        key="temp_uploader",
    )
    permanent = st.checkbox(
        "永久加入当前知识库（默认仅本次会话临时结合）",
        value=False,
        key="permanent",
    )
    confirm_write = False
    if permanent:
        if collection == "steel_batch02":
            st.warning(
                "当前为评测基线库 `steel_batch02`，永久写入将改变 "
                "2,826 块基线，建议新建集合或使用默认临时结合。",
                icon=":material/warning:",
            )
        else:
            st.warning(
                "永久写入会修改当前 Chroma collection 与 manifest。",
                icon=":material/warning:",
            )
        confirm_write = st.checkbox(
            "我确认写入当前 Chroma collection 与 manifest",
            value=False,
            key="confirm_write",
        )

    if st.button("加载上传资料", key="load_uploads", width="stretch"):
        try:
            messages, _success = process_uploads(
                uploaded_files,
                permanent=permanent,
                confirm=confirm_write,
                collection=collection,
                embedder=get_embedder(),
            )
        except Exception as exc:  # noqa: BLE001 - 缺少 Key / 网络异常需可见
            st.error(f"加载资料失败：{type(exc).__name__}: {exc}")
        else:
            for level, message in messages:
                if level == "success":
                    st.success(message)
                elif level == "warning":
                    st.warning(message)
                else:
                    st.error(message)

    temp_docs = st.session_state.get("temp_docs") or {}
    if temp_docs:
        if st.button("清空临时资料", key="clear_temp", width="stretch"):
            st.session_state.temp_docs = {}
            st.session_state.temp_index = None
            temp_docs = {}
            st.success("已清空临时资料。")
        if temp_docs:
            st.caption("当前已挂载临时资料：")
            st.markdown(
                "\n".join(f"- `{name}`" for name in sorted(temp_docs))
            )

    retrieval_only = st.checkbox(
        "仅检索模式（不调用 LLM，零生成费用）",
        value=False,
        key="retrieval_only",
    )

v2 = mode == V2_LABEL
temp_docs = st.session_state.get("temp_docs") or {}
temp_index = st.session_state.get("temp_index")
signature = (
    collection,
    v2,
    top_k,
    bool(retrieval_only),
    tuple(sorted(temp_docs)),
)

question = st.text_area(
    "问题",
    key="question",
    height=120,
    placeholder=(
        "输入钢铁标准、工艺或专利问题，例如："
        "06Cr19Ni10 的 Rp0.2 最低要求是多少？"
    ),
)
submitted = st.button(
    "开始检索与问答",
    key="submit",
    type="primary",
    icon=":material/search:",
)
if submitted:
    st.session_state.auto_run = True

rendered_live = False
if st.session_state.auto_run and question.strip():
    st.session_state.auto_run = False
    try:
        engine = get_engine(collection, v2, top_k)
        run_query(
            question,
            engine=engine,
            temp_index=temp_index,
            retrieval_only=retrieval_only,
            v2=v2,
            signature=signature,
        )
        rendered_live = True
    except Exception as exc:  # noqa: BLE001 - 页面错误必须可见
        st.session_state.result = None
        st.error(f"{type(exc).__name__}: {exc}", title="问答失败")
elif st.session_state.auto_run:
    st.session_state.auto_run = False
    st.warning("请先输入问题。")

result: AnswerResult | None = st.session_state.get("result")
if result is not None and not rendered_live:
    if st.session_state.get("result_sig") != signature:
        st.info("检索配置或临时资料已变更，请重新运行问题以查看对应结果。")
    else:
        render_status(result, v2)
        if result.retrieval_only:
            st.subheader("检索证据")
            st.markdown("**仅检索模式**：未调用 LLM，零生成费用。")
            if not result.grounded:
                st.error(result.answer, title="门控拒答")
        else:
            st.subheader("回答")
            with st.container(border=True):
                st.markdown(result.answer)
        render_evidence(result)
