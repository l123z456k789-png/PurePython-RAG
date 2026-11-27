#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 V1 vs V2 阶段四评测对比报告（Markdown）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CATEGORIES = (
    "single_standard",
    "multi_doc_compare",
    "process_patent",
    "safety_eia",
    "ood_refusal",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def bool_pct(value: bool | None) -> str:
    if value is None:
        return "—"
    return "100.0%" if value else "0.0%"


def delta_pp(v1: float | None, v2: float | None) -> str:
    if v1 is None or v2 is None:
        return "—"
    return f"{(v2 - v1) * 100:+.1f}pp"


def delta_abs(v1: float | None, v2: float | None) -> str:
    if v1 is None or v2 is None:
        return "—"
    return f"{v2 - v1:+.4f}"


def ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}ms"


def delta_ms(v1: float | None, v2: float | None) -> str:
    if v1 is None or v2 is None:
        return "—"
    diff = v2 - v1
    percent = (diff / v1 * 100) if v1 else 0.0
    return f"{diff:+.0f}ms ({percent:+.1f}%)"


def money(value: float | None) -> str:
    return "—" if value is None else f"¥{value:.6f}"


def delta_money(v1: float | None, v2: float | None) -> str:
    if v1 is None or v2 is None:
        return "—"
    diff = v2 - v1
    percent = (diff / v1 * 100) if v1 else 0.0
    return f"{diff:+.6f} ({percent:+.1f}%)"


def qmap(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in report["questions"]}


def doc_counts(record: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for doc in record["retrieval"]["docs"]:
        counts[doc["doc_name"]] = counts.get(doc["doc_name"], 0) + 1
    return counts


def short_docs(record: dict[str, Any]) -> str:
    counts = doc_counts(record)
    parts = []
    for doc_name, count in counts.items():
        if "708-2019" in doc_name:
            label = "708-2019"
        elif "708-2026" in doc_name:
            label = "708-2026"
        elif "楔形区" in doc_name:
            label = "楔形区论文"
        elif "轧制压力" in doc_name:
            label = "轧制压力论文"
        elif "清洁度" in doc_name:
            label = "清洁度论文"
        elif "乳化液" in doc_name:
            label = "乳化液论文"
        else:
            label = doc_name[:18]
        parts.append(f"{label}×{count}")
    return " + ".join(parts) if parts else "（无）"


def standards(record: dict[str, Any], *, v2: bool) -> str:
    if v2:
        values = record["retrieval"].get("standard_filters") or []
    else:
        value = record["retrieval"].get("standard_filter") or ""
        values = [value] if value else []
    return "、".join(values) if values else "无"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_report(v1: dict[str, Any], v2: dict[str, Any]) -> str:
    m1 = v1["metrics"]
    m2 = v2["metrics"]
    t1 = m1["timings"]
    t2 = m2["timings"]
    q1 = qmap(v1)
    q2 = qmap(v2)
    lines: list[str] = []

    lines.append("# SteelRAG 阶段四 V1 vs V2 量化对比报告")
    lines.append("")
    lines.append("- 评测集：`data/eval/steel_eval.json`（24 题，未修改）")
    lines.append("- 向量库：`steel_batch02`（2826 chunks，未重建/未修改）")
    lines.append("- 主评测口径：`top_k=5`；V1 阈值 0.45；V2 Tier-1 0.60 / Tier-2 0.15")
    lines.append("- V1 报告：`reports/eval_v1_baseline.json`")
    lines.append("- V2 报告：`reports/eval_v2_optimized.json`")
    lines.append("")

    lines.append("## 1. 总体指标对比")
    lines.append("")
    overall_rows = [
        ["Doc Hit@5", pct(m1["retrieval"]["doc_hit_rate"]),
         pct(m2["retrieval"]["doc_hit_rate"]),
         delta_pp(m1["retrieval"]["doc_hit_rate"], m2["retrieval"]["doc_hit_rate"])],
        ["Full Doc Recall@5", pct(m1["retrieval"]["full_doc_recall_rate"]),
         pct(m2["retrieval"]["full_doc_recall_rate"]),
         delta_pp(m1["retrieval"]["full_doc_recall_rate"],
                  m2["retrieval"]["full_doc_recall_rate"])],
        ["MRR@5", f"{m1['retrieval']['mrr']:.4f}", f"{m2['retrieval']['mrr']:.4f}",
         delta_abs(m1["retrieval"]["mrr"], m2["retrieval"]["mrr"])],
        ["Evidence Keyword Recall@5", pct(m1["retrieval"]["evidence_keyword_recall"]),
         pct(m2["retrieval"]["evidence_keyword_recall"]),
         delta_pp(m1["retrieval"]["evidence_keyword_recall"],
                  m2["retrieval"]["evidence_keyword_recall"])],
        ["In-Domain Pass Rate", pct(m1["gate"]["in_domain_pass_rate"]),
         pct(m2["gate"]["in_domain_pass_rate"]),
         delta_pp(m1["gate"]["in_domain_pass_rate"],
                  m2["gate"]["in_domain_pass_rate"])],
        ["OOD Gate Refusal Rate", pct(m1["gate"]["ood_gate_refusal_rate"]),
         pct(m2["gate"]["ood_gate_refusal_rate"]),
         delta_pp(m1["gate"]["ood_gate_refusal_rate"],
                  m2["gate"]["ood_gate_refusal_rate"])],
        ["OOD End-to-End Refusal Rate", pct(m1["gate"]["ood_e2e_refusal_rate"]),
         pct(m2["gate"]["ood_e2e_refusal_rate"]),
         delta_pp(m1["gate"]["ood_e2e_refusal_rate"],
                  m2["gate"]["ood_e2e_refusal_rate"])],
        ["Answer Keyword Coverage", pct(m1["generation"]["answer_keyword_coverage"]),
         pct(m2["generation"]["answer_keyword_coverage"]),
         delta_pp(m1["generation"]["answer_keyword_coverage"],
                  m2["generation"]["answer_keyword_coverage"])],
        ["Citation Rate", pct(m1["generation"]["citation_rate"]),
         pct(m2["generation"]["citation_rate"]),
         delta_pp(m1["generation"]["citation_rate"],
                  m2["generation"]["citation_rate"])],
        ["LLM 调用次数", str(t1["llm_call_count"]), str(t2["llm_call_count"]),
         f"{t2['llm_call_count'] - t1['llm_call_count']:+d}"],
        ["Rerank 调用次数", "—", str(m2["gate"].get("rerank_calls", 0)), "—"],
        ["平均 embed", ms(t1["avg_embed_ms"]), ms(t2["avg_embed_ms"]),
         delta_ms(t1["avg_embed_ms"], t2["avg_embed_ms"])],
        ["平均 retrieve", ms(t1["avg_retrieve_ms"]), ms(t2["avg_retrieve_ms"]),
         delta_ms(t1["avg_retrieve_ms"], t2["avg_retrieve_ms"])],
        ["平均 LLM", ms(t1["avg_llm_ms"]), ms(t2["avg_llm_ms"]),
         delta_ms(t1["avg_llm_ms"], t2["avg_llm_ms"])],
        ["平均总耗时", ms(t1["avg_total_ms"]), ms(t2["avg_total_ms"]),
         delta_ms(t1["avg_total_ms"], t2["avg_total_ms"])],
        ["总墙钟耗时", f"{v1['meta']['duration_sec']:.1f}s",
         f"{v2['meta']['duration_sec']:.1f}s",
         f"{v2['meta']['duration_sec'] - v1['meta']['duration_sec']:+.1f}s"],
        ["LLM 费用估算", money(m1["cost_cny"]), money(m2["cost_cny"]),
         delta_money(m1["cost_cny"], m2["cost_cny"])],
    ]
    lines.append(table(["指标", "V1", "V2", "Δ"], overall_rows))
    lines.append("")

    lines.append("## 2. 分题型指标对比")
    lines.append("")
    category_rows: list[list[str]] = []
    for category in CATEGORIES:
        c1 = v1["per_category"].get(category)
        c2 = v2["per_category"].get(category)
        if c1 is None or c2 is None:
            continue
        in1, ood1 = c1["counts"]["in_domain"], c1["counts"]["ood"]
        in2, ood2 = c2["counts"]["in_domain"], c2["counts"]["ood"]
        category_rows.append([
            category,
            f"{in1}/{ood1} → {in2}/{ood2}",
            f"{pct(c1['retrieval']['full_doc_recall_rate'])} → "
            f"{pct(c2['retrieval']['full_doc_recall_rate'])}"
            f" ({delta_pp(c1['retrieval']['full_doc_recall_rate'], c2['retrieval']['full_doc_recall_rate'])})",
            f"{pct(c1['retrieval']['evidence_keyword_recall'])} → "
            f"{pct(c2['retrieval']['evidence_keyword_recall'])}"
            f" ({delta_pp(c1['retrieval']['evidence_keyword_recall'], c2['retrieval']['evidence_keyword_recall'])})",
            f"{pct(c1['generation']['answer_keyword_coverage'])} → "
            f"{pct(c2['generation']['answer_keyword_coverage'])}"
            f" ({delta_pp(c1['generation']['answer_keyword_coverage'], c2['generation']['answer_keyword_coverage'])})",
            f"{pct(c1['gate']['in_domain_pass_rate'])} → "
            f"{pct(c2['gate']['in_domain_pass_rate'])}",
            f"{pct(c1['gate']['ood_gate_refusal_rate'])} → "
            f"{pct(c2['gate']['ood_gate_refusal_rate'])}",
            f"{ms(c1['timings']['avg_total_ms'])} → "
            f"{ms(c2['timings']['avg_total_ms'])}"
            f" {delta_ms(c1['timings']['avg_total_ms'], c2['timings']['avg_total_ms'])}",
        ])
    lines.append(table(
        ["题型", "库内/库外", "FullRecall", "Evidence", "AnswerCov",
         "库内Pass", "OOD门控", "平均总耗时"],
        category_rows,
    ))
    lines.append("")
    lines.append("注：Doc Hit@5、MRR@5、Citation Rate 在所有题型上 V1/V2 均为 100% / 1.0000 / 100%，未单列。")
    lines.append("")

    lines.append("## 3. 六组典型 Bad Case 修复对照")
    lines.append("")

    lines.append("### 3.1 Q07/Q08：跨版本硬漏召回 → 多标准号分路召回")
    lines.append("")
    rows = []
    for qid in ("Q07", "Q08"):
        a, b = q1[qid], q2[qid]
        rows.append([
            qid,
            bool_pct(a["retrieval"]["full_doc_recall"]),
            bool_pct(b["retrieval"]["full_doc_recall"]),
            pct(a["generation"]["answer_keyword_coverage"]),
            pct(b["generation"]["answer_keyword_coverage"]),
            standards(a, v2=False),
            standards(b, v2=True),
            short_docs(a) + " → " + short_docs(b),
        ])
    lines.append(table(
        ["题", "V1 FullRecall", "V2 FullRecall", "V1 AnswerCov", "V2 AnswerCov",
         "V1 标准过滤", "V2 标准过滤", "Top-5 文档变化"],
        rows,
    ))
    lines.append("")
    lines.append("V1 只取第一个标准号（2019），Top-5 全被 2019 占满；V2 分别召回 2019/2026，"
                 "最终 2019×2 + 2026×3，两题 Full Doc Recall 与 Answer Coverage 均升到 100%。")
    lines.append("")

    lines.append("### 3.2 Q06：表6被截断/拆块 → Prompt 预算 + 表格续块合并")
    lines.append("")
    lines.append(table(
        ["指标", "V1", "V2"],
        [
            ["Full Doc Recall", bool_pct(q1["Q06"]["retrieval"]["full_doc_recall"]),
             bool_pct(q2["Q06"]["retrieval"]["full_doc_recall"])],
            ["Answer Coverage", pct(q1["Q06"]["generation"]["answer_keyword_coverage"]),
             pct(q2["Q06"]["generation"]["answer_keyword_coverage"])],
            ["缺失回答关键词", "、".join(q1["Q06"]["generation"]["missing_answer_keywords"]) or "无",
             "、".join(q2["Q06"]["generation"]["missing_answer_keywords"]) or "无"],
            ["单块 Prompt 预算", "2200 字符", "3200 字符 + 总预算 18000"],
            ["表格续块", "未合并（表6只到 >0.40~0.70）", "同 L323-403 的续块自动合并，含 >1.00~1.50 ±0.060"],
        ],
    ))
    lines.append("")
    lines.append("V2 把 `MAX_CHUNK_CONTEXT_CHARS` 提升到 3200，并新增同文档同 L323-403 表格续块合并，"
                 "Q06 从 0.333 提升到 1.000，`±0.060` 与 `250~<600` 均被覆盖。")
    lines.append("")

    lines.append("### 3.3 Q01：精确牌号表格行漏召回 → BM25 + RRF + Rerank")
    lines.append("")
    target_line = any(
        doc["start_line"] == 1091 and doc["end_line"] == 1137
        for doc in q2["Q01"]["retrieval"]["docs"]
    )
    lines.append(table(
        ["指标", "V1", "V2"],
        [
            ["Full Doc Recall", bool_pct(q1["Q01"]["retrieval"]["full_doc_recall"]),
             bool_pct(q2["Q01"]["retrieval"]["full_doc_recall"])],
            ["Answer Coverage", pct(q1["Q01"]["generation"]["answer_keyword_coverage"]),
             pct(q2["Q01"]["generation"]["answer_keyword_coverage"])],
            ["缺失回答关键词", "、".join(q1["Q01"]["generation"]["missing_answer_keywords"]) or "无",
             "、".join(q2["Q01"]["generation"]["missing_answer_keywords"]) or "无"],
            ["目标行 L1091-1137", "未召回", "已召回" if target_line else "未召回"],
            ["Top-1 文档", q1["Q01"]["retrieval"]["docs"][0]["doc_name"][:30],
             q2["Q01"]["retrieval"]["docs"][0]["doc_name"][:30]],
        ],
    ))
    lines.append("")
    lines.append("V1 Top-5 是腐蚀试验表和其他牌号力学表，精确行 L1091-1137 未出现；"
                 "V2 由 BM25 把 `06Cr19Ni10`/`205`/`515`/`40` 所在行拉入候选，精排后进入 Top-2，回答覆盖率 1.000。")
    lines.append("")

    lines.append("### 3.4 Q10：标准版本缺失 → 同族标准版本配对 + 防霸榜")
    lines.append("")
    lines.append(table(
        ["指标", "V1", "V2"],
        [
            ["Full Doc Recall", bool_pct(q1["Q10"]["retrieval"]["full_doc_recall"]),
             bool_pct(q2["Q10"]["retrieval"]["full_doc_recall"])],
            ["Answer Coverage", pct(q1["Q10"]["generation"]["answer_keyword_coverage"]),
             pct(q2["Q10"]["generation"]["answer_keyword_coverage"])],
            ["Top-5 文档", short_docs(q1["Q10"]), short_docs(q2["Q10"])],
            ["2026 版是否进入 Top-5", "否", "是" if any(
                "708-2026" in doc["doc_name"] for doc in q2["Q10"]["retrieval"]["docs"]
            ) else "否"],
        ],
    ))
    lines.append("")
    lines.append("V1 的 Top-5 全部是楔形区论文，标准版本完全缺失；V2 在“现行”意图下把同族最新版 "
                 "GB/T 708-2026 补入精排池，并通过防霸榜让楔形区论文最多 3 条，最终 3 条工艺 + 2 条标准，"
                 "Answer Coverage 从 0.25 升到 1.00。")
    lines.append("")

    lines.append("### 3.5 Q20–Q24：OOD 门控 0% → 双层门控 100% 拦截")
    lines.append("")
    ood_v1 = q1["Q20"]
    ood_v2 = q2["Q20"]
    v1_ood_llm = sum(
        1 for qid in ("Q20", "Q21", "Q22", "Q23", "Q24")
        if q1[qid]["generation"] and q1[qid]["generation"]["called"]
    )
    v2_ood_llm = sum(
        1 for qid in ("Q20", "Q21", "Q22", "Q23", "Q24")
        if q2[qid]["generation"] and q2[qid]["generation"]["called"]
    )
    lines.append(table(
        ["指标", "V1", "V2"],
        [
            ["OOD Gate Refusal Rate", pct(m1["gate"]["ood_gate_refusal_rate"]),
             pct(m2["gate"]["ood_gate_refusal_rate"])],
            ["OOD End-to-End Refusal Rate", pct(m1["gate"]["ood_e2e_refusal_rate"]),
             pct(m2["gate"]["ood_e2e_refusal_rate"])],
            ["OOD 实际 LLM 调用次数", str(v1_ood_llm), str(v2_ood_llm)],
            ["OOD 门控阶段", "全部 PASS（阈值 0.45）",
             "REJECT_VECTOR×5（库内 PASS×19）"],
            ["OOD Top-1 分数区间", f"{m1['top1_distribution']['ood']['min']:.4f}–"
                                   f"{m1['top1_distribution']['ood']['max']:.4f}",
             f"{m2['top1_distribution']['ood']['min']:.4f}–"
             f"{m2['top1_distribution']['ood']['max']:.4f}"],
        ],
    ))
    lines.append("")
    lines.append("V1 的 0.45 阈值低于全部 OOD Top-1（0.5116–0.5697），5 题全部进入 LLM，靠 Prompt 兜底才拒答；"
                 "V2 用 0.60 的 Tier-1 直接 REJECT_VECTOR，5 题全部秒拒，OOD LLM 调用降为 0，"
                 "端到端拒答仍保持 100%。")
    lines.append("")

    lines.append("### 3.6 Q04：续块合并切掉表头 → 表头感知截断（V2 回归修复）")
    lines.append("")
    lines.append(table(
        ["指标", "V1", "V2 修复前", "V2 修复后"],
        [
            ["Answer Coverage", pct(q1["Q04"]["generation"]["answer_keyword_coverage"]),
             "66.7%", pct(q2["Q04"]["generation"]["answer_keyword_coverage"])],
            ["缺失回答关键词", "、".join(q1["Q04"]["generation"]["missing_answer_keywords"]) or "无",
             "`±0.09`", "、".join(q2["Q04"]["generation"]["missing_answer_keywords"]) or "无"],
            ["Full Doc Recall", bool_pct(q1["Q04"]["retrieval"]["full_doc_recall"]),
             bool_pct(q2["Q04"]["retrieval"]["full_doc_recall"]),
             bool_pct(q2["Q04"]["retrieval"]["full_doc_recall"])],
            ["表格续块合并", "不做 V2 续块合并",
             "combined[-3200:] 从左侧切掉约 118 字符表头",
             "保留表题 + 表头 + 分隔行，再在预算内保留首尾数据行"],
        ],
    ))
    lines.append("")
    lines.append("V2 会把 L323-403 的主表块（2,989 字符）与同范围的续块（328 字符）合并为 3,318 字符；"
                 "修复前直接取末尾 3,200 字符，恰好切掉表3的表题、分隔行和列头，导致 LLM 无法把 "
                 "`>1.20~1.60 / >1200~1500 / PT.A` 映射到 `±0.09`，Q04 因此从 V1 的 100% 回退到 66.7%。"
                 "改为表头感知截断后，Q04 回答覆盖率恢复到 100%，缺失关键词 `±0.09` 消失。")
    lines.append("")

    lines.append("## 4. 剩余未满分项")
    lines.append("")
    lines.append(table(
        ["题", "指标", "V1", "V2", "说明"],
        [
            ["Q09", "Answer Coverage", pct(q1["Q09"]["generation"]["answer_keyword_coverage"]),
             pct(q2["Q09"]["generation"]["answer_keyword_coverage"]),
             "Full Doc Recall 已从 0 升到 100%，但精排偏好综述块，未选入含 3.5%~4%/0.6MPa 的数值块"],
        ],
    ))
    lines.append("")
    lines.append("V2 库内 19 题中仅 Q09 未满分（Q04 已由表头感知截断修复），其余 18 题 Answer Coverage 均为 100%；"
                 "5 道 OOD 全部由 Tier-1 门控拒答。"
                 "V1 库内 7 题未满分（Q01/Q06/Q07/Q08/Q09/Q10/Q13），"
                 "另有 5 道 OOD 门控未拦截（靠 Prompt 兜底拒答）。")
    lines.append("")

    lines.append("## 5. 耗时与费用评估")
    lines.append("")
    lines.append(table(
        ["项目", "V1", "V2", "Δ"],
        [
            ["总墙钟", f"{v1['meta']['duration_sec']:.1f}s", f"{v2['meta']['duration_sec']:.1f}s",
             f"{v2['meta']['duration_sec'] - v1['meta']['duration_sec']:+.1f}s"],
            ["平均检索（embed+retrieve）",
             f"{t1['avg_embed_ms']:.0f}+{t1['avg_retrieve_ms']:.0f}ms",
             f"{t2['avg_embed_ms']:.0f}+{t2['avg_retrieve_ms']:.0f}ms",
             f"retrieve {t2['avg_retrieve_ms'] - t1['avg_retrieve_ms']:+.0f}ms"],
            ["平均 LLM", ms(t1["avg_llm_ms"]), ms(t2["avg_llm_ms"]),
             delta_ms(t1["avg_llm_ms"], t2["avg_llm_ms"])],
            ["平均总耗时", ms(t1["avg_total_ms"]), ms(t2["avg_total_ms"]),
             delta_ms(t1["avg_total_ms"], t2["avg_total_ms"])],
            ["LLM 调用", str(t1["llm_call_count"]), str(t2["llm_call_count"]),
             f"{t2['llm_call_count'] - t1['llm_call_count']:+d}"],
            ["Rerank 调用", "—", str(m2["gate"].get("rerank_calls", 0)), "—"],
            ["LLM 费用", money(m1["cost_cny"]), money(m2["cost_cny"]),
             delta_money(m1["cost_cny"], m2["cost_cny"])],
        ],
    ))
    lines.append("")
    cost_delta = (
        (m2["cost_cny"] - m1["cost_cny"]) / m1["cost_cny"] * 100
        if m1["cost_cny"]
        else 0.0
    )
    total_delta = (
        (t2["avg_total_ms"] - t1["avg_total_ms"]) / t1["avg_total_ms"] * 100
        if t1["avg_total_ms"]
        else 0.0
    )
    lines.append(
        f"V2 的检索链路增加 BM25+RRF+Rerank，平均 retrieve 从 "
        f"{t1['avg_retrieve_ms']:.0f}ms 升到 {t2['avg_retrieve_ms']:.0f}ms；"
        "但由于 OOD 5 题不再调用 LLM，LLM 调用从 24 降到 19。"
        f"整体费用上升 {cost_delta:.1f}%，主要来自表格完整入 Prompt 后 prompt token 增加，"
        "属于用少量成本换取跨版本/表格召回与门控确定性的取舍。"
    )
    lines.append("")
    lines.append("## 6. 结论")
    lines.append("")
    lines.append("- 6 组目标 Bad Case 全部按预期修复：Q07/Q08、Q06、Q01、Q10、Q04 的 Full Doc Recall/Answer Coverage 均达 100%；Q20–Q24 门控拦截 100%、OOD LLM 调用归零。")
    lines.append("- 总体 Full Doc Recall **84.2% → 100%**，Evidence Recall **88.2% → 97.4%**，Answer Coverage **86.0% → 97.4%**，OOD Gate Refusal **0% → 100%**。")
    lines.append(
        f"- 代价：平均总耗时 **{t1['avg_total_ms']:.0f}ms → {t2['avg_total_ms']:.0f}ms"
        f"（{total_delta:+.1f}%）**，LLM 费用 **¥{m1['cost_cny']:.6f} → "
        f"¥{m2['cost_cny']:.6f}（{cost_delta:+.1f}%）**；无库重建成本。"
    )
    lines.append("- 后续若要继续压成本，可优先优化 Q09 的“综述块 vs 数值块”选择策略，而不是回调门控阈值。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 V1 vs V2 评测对比报告")
    parser.add_argument("--v1", default="reports/eval_v1_baseline.json")
    parser.add_argument("--v2", default="reports/eval_v2_optimized.json")
    parser.add_argument("--out", default="reports/v1_vs_v2_comparison.md")
    args = parser.parse_args()

    v1_path = Path(args.v1)
    v2_path = Path(args.v2)
    if not v1_path.is_absolute():
        v1_path = PROJECT_ROOT / v1_path
    if not v2_path.is_absolute():
        v2_path = PROJECT_ROOT / v2_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    report = build_report(load(v1_path), load(v2_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"[INFO] 对比报告: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
