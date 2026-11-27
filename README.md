# SteelRAG

[![Tests](https://github.com/l123z456k789-png/PurePython-RAG/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/l123z456k789-png/PurePython-RAG/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

**100% 原生 Python、零重框架的通用轻量 RAG 参考架构**

离线建库与在线问答解耦 · 手写 BM25 + 向量 RRF 混合检索 · Cross-Encoder 精排防霸榜 · 双层置信度门控 · 基于 SHA-256 的文档级热更新 · 会话级临时外挂文档联合问答

[![Web Demo](docs/assets/demo_ui.png)](docs/assets/demo_ui.png)

> 截图使用 `data/sample_md/` 中的 100% 虚构示例语料，不包含任何真实标准、专利、论文或环评原文。

SteelRAG 不是一个绑定某个行业的聊天壳，而是一套可以直接阅读、修改和迁移的 RAG 参考实现。它刻意不引入 LangChain、LlamaIndex、Ragas 等重框架：Markdown 加载、章节/表格切分、BM25、RRF、精排、门控、引用约束与增量同步全部是可直接调试的原生 Python 代码。核心引擎只认标准 Markdown，把 `--md-dir` 换成你自己的 `.md` 目录，即可零改动迁移到法律、医疗、研发文档、个人笔记等任意知识库领域。

仓库名与 Python 包名 `steelrag` 为保持历史兼容而保留；钢铁行业文档评测仅作为**垂直领域实测 Benchmark 案例**，不是引擎的能力边界。

## 1. 这套架构解决什么问题

很多 RAG Demo 在“能跑”之后就停住了：召回靠单路向量，排序靠相似度，答不了的问题也硬答，文档更新只能整库重建。SteelRAG 把这些问题拆成可独立验证的工程模块：

1. **100% 原生 Python，零重框架**：检索、BM25、RRF、门控与评测全部手写，不引入 LangChain、LlamaIndex、Ragas 等重依赖；核心包只使用 Chroma、OpenAI SDK、python-dotenv 与 Rich 等轻量依赖。
2. **解析与核心解耦**：PDF 分诊、MarkItDown / 视觉转稿、Markdown 清洗放在 `tools/`，不反向依赖 `steelrag/`；清洗规则幂等、可复核，核心问答包不感知上游排版细节。
3. **离线建库与在线问答解耦**：建库负责切分、向量化与写入 Chroma；在线链路只读同一份 collection，V1/V2 共用索引即可做受控对比，无需重建向量库。
4. **手写 BM25 + 向量 RRF 混合检索**：向量召回负责语义相近，BM25 负责牌号、标准号、表格数值等精确 token；两路结果用 Reciprocal Rank Fusion 融合，避免单路召回的结构性漏召。
5. **Cross-Encoder 精排防霸榜**：`bge-reranker-v2-m3` 对候选逐对打分，配合跨文档多样性约束，防止单一长文档占满 Top-K，把真正包含证据的片段挤出去。
6. **双层置信度门控**：Tier-1 用向量 Top-1 阈值直接拦截库外问题，Tier-2 用精排 Top-1 阈值复核；任一层不通过都不调用 LLM。Tier-1 拦截时跳过 LLM 与精排调用（仅产生一次查询向量化开销），Tier-2 拦截时跳过 LLM 调用（已产生一次查询向量化与精排开销）。
7. **基于 SHA-256 的 `--sync` 文档级热更新**：manifest 记录每篇文档的 `source_file`、SHA-256、`chunk_count` 与 `embed_model`。未改文档 0 次 Embedding；修改文档先完成切分 + Embedding，成功后才删除旧块；删除文档只删对应 `doc_name`。
8. **会话级临时外挂文档**：网页端上传的 `.md` / `.txt` 默认只在本次会话内存中切分、向量化，并与库内结果联合检索；不改 Chroma、不写硬盘。勾选永久写入并二次确认后，才落盘并更新 collection 与 manifest。
9. **引用约束与可观测性**：回答带 `[1][2]` 引用，`--debug` 输出 vector / BM25 / RRF / rerank 分数、正文摘要与 Prompt 字符数；精排异常时显式降级为 RRF 并给出黄色提示。

## 2. 案例定位：钢铁行业文档 Benchmark

仓库中保留的钢铁行业数据只用于回答一个问题：**这套通用检索与门控架构，在真实、脏、表格密集的垂直文档上到底能提升多少？**

- Benchmark 语料为 20 份钢铁国标、专利、论文与环评报告，清洗后入库 2,826 个可溯源片段。
- 评测集为 24 题（19 道库内 + 5 道库外），对比 V1 纯向量基线与 V2 混合检索 + 精排 + 双层门控。
- **真实测试语料因版权原因未随仓库上传**；仓库只保留汇总指标与评测方法，逐题评测明细中的原文预览也不随仓库发布。复现完整 Benchmark 需要自行准备有合法使用权的语料。
- 示例语料 `data/sample_md/` 为 100% 虚构原创内容，仅用于一键跑通建库、检索、门控与问答流程。

## 3. 系统架构

```mermaid
flowchart LR
    subgraph OFFLINE["离线建库"]
        direction LR
        A["Markdown 语料<br/>（任意领域）"] --> B["章节 / 表格切分"]
        B --> C["bge-m3 向量化"]
        C --> D[("Chroma collection")]
        B --> E["manifest<br/>SHA-256 / chunk_count"]
    end

    subgraph ONLINE["在线问答"]
        direction LR
        G["用户问题"] --> H["标准号 / 关键词解析"]
        H --> I["向量召回"]
        D --> I
        H --> J["BM25 召回"]
        I --> K["RRF 融合"]
        J --> K
        K --> L{"Tier-1 门控<br/>vector Top-1 阈值"}
        L -- "拒绝" --> R["门控拒答<br/>跳过 LLM 与精排"]
        L -- "通过" --> M["Cross-Encoder 精排<br/>跨文档防霸榜"]
        M --> N{"Tier-2 门控<br/>rerank Top-1 阈值"}
        N -- "拒绝" --> R
        N -- "通过" --> O["LLM 带引用生成"]
        O --> P["回答 + [1][2] 引用"]
    end
```

V1 对照链路只保留「单标准号过滤 → 纯向量 Top-K → 单层阈值 → LLM」，不经过 BM25/RRF/Rerank/Tier-2。V2 才启用多标准号分路召回、同族版本配对与跨文档防霸榜。该 V1/V2 对照是评测方法论的一部分；迁移到其他领域时，可以只保留 V2 链路。

## 4. Quick Start：用自带虚构语料跑通

以下命令以 Windows PowerShell 为例；Linux/macOS 把 `.venv\Scripts\` 换成 `.venv/bin/` 即可。项目根目录记为 `<project_root>`。

### 4.1 安装

```powershell
cd <project_root>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 如需运行单元测试，再安装开发依赖
python -m pip install -r requirements-dev.txt
```

要求 Python 3.10+；当前验证环境为 Python 3.12.10。

### 4.2 配置 `.env`

```powershell
Copy-Item .env.example .env
```

编辑根目录 `.env`，填入两个 Key：

```dotenv
SILICONFLOW_API_KEY=你的硅基流动Key
DEEPSEEK_API_KEY=你的DeepSeekKey
```

`.env` 已被 `.gitignore` 忽略，不会提交；`steelrag/config.py` 只在启动时从根目录 `.env` 读取，不会把 Key 写入日志或终端。只想体验检索与门控、不想产生生成费用时，使用 `--retrieval-only`。

### 4.3 用示例语料建库

```powershell
# 1) 先 dry-run，确认切分结果，不调用 Embedding API
python scripts/build_index.py --md-dir data/sample_md --collection sample_demo --dry-run

# 2) 正式建库（3 份虚构短文档，Embedding 调用量很小）
python scripts/build_index.py --md-dir data/sample_md --collection sample_demo
```

示例文档覆盖合金手册、涂覆工艺规范与实验室安全指南，包含 `# / ##` 标题和 Markdown 表格，足以验证章节切分、表格切分、BM25 精确 token、精排与门控链路。

### 4.4 命令行问答

```powershell
# 默认 V2：混合检索 + Rerank + 双层门控
python scripts/ask.py -q "Nimbus-7 在 650°C 下的屈服强度和延伸率是多少？" --collection sample_demo --debug

# 仅检索 + 门控，不调用 LLM（零生成费用）
python scripts/ask.py -q "Aurora-3 与 Aurora-3L 的固化温度窗口有何差异？" --collection sample_demo --retrieval-only --debug

# 交互式循环；exit / quit 退出
python scripts/ask.py --collection sample_demo
```

### 4.5 启动网页 Demo

```powershell
.venv\Scripts\streamlit run app.py
```

浏览器打开 `http://localhost:8501`。把左侧“向量库名称”改为 `sample_demo`，即可用示例语料体验流式回答、仅检索模式、检索证据面板与临时上传联合问答。

### 4.6 运行单元测试

```powershell
.venv\Scripts\pytest
```

若尚未安装测试依赖，先运行 `python -m pip install -r requirements-dev.txt`。当前为 70 项测试，覆盖切分、BM25 缓存、V1/V2 检索、门控、流式生成、`--sync` 增量同步、临时索引与 Streamlit AppTest 冒烟。测试使用假引擎/假 Embedder，不调用外部 API，不写真实 Chroma。

### 4.7 迁移到你自己的领域

1. 把有合法使用权的 `.md` 文档放进任意目录，例如 `data/my_docs/`。
2. 运行 `python scripts/build_index.py --md-dir data/my_docs --collection my_docs`。
3. 运行 `python scripts/ask.py -q "你的问题" --collection my_docs`。
4. 如需调整门控阈值，修改 `steelrag/config.py` 中的 `SIMILARITY_THRESHOLD` / `RERANK_THRESHOLD`，并用你自己的评测集校准。
5. 网页端把 collection 改为 `my_docs` 即可，无需改核心代码。

核心引擎不依赖“钢铁”字段、标准号规则或任何行业词表；行业相关的只有示例问题、评测集与上游 PDF 工具。

## 5. 核心实现说明

### 5.1 切分与建库

`steelrag/ingest/loader.py` 读取 Markdown，`splitter.py` 按标题层级与表格边界切分。超长表格优先在行边界拆分，并保留表题、表头与分隔行；无法安全拆分时退化为章节块。每个 chunk 保存 `doc_name`、`source_file`、`heading_path`、`start_line`、`end_line`、`chunk_type` 与 `split_strategy`，便于引用溯源。

### 5.2 BM25 + 向量 RRF

`steelrag/rag/bm25.py` 是纯 Python BM25：中文按 unigram/bigram，英文与牌号、标准号、希腊字母按技术 token 保留。`retriever.py` 同时取向量 Top-K 与 BM25 Top-K，用 RRF 融合排名。BM25 索引按内容指纹缓存，文档更新后自动失效。

### 5.3 Cross-Encoder 精排与防霸榜

`bge-reranker-v2-m3` 对 RRF 候选逐对打分。V2 在精排后施加跨文档多样性约束，避免单一长文档占满 Top-K；精排超时或异常时回退到 RRF，并在结果中标记 `rerank_fallback` / `rerank_error`，不静默降级。

<details>
<summary>查看展开后的检索证据与打分明细截图</summary>

![检索证据与打分明细](docs/assets/demo_evidence.png)

</details>

### 5.4 双层门控

Tier-1 用查询向量与库内 Top-1 的相似度拦截明显库外问题；Tier-2 用精排 Top-1 分数复核“语义相近但证据不足”的情况。阈值是领域相关的：钢铁 Benchmark 使用 Tier-1 `0.60`、Tier-2 `0.15`；迁移到其他领域时，应先用一批库内/库外问题校准，不要直接照搬。

### 5.5 `--sync` 文档级热更新

`data/chroma/manifest_<collection>.json` 记录每个 `doc_name` 的 `source_file`、SHA-256、`chunk_count` 与 `embed_model`。同步流程：

1. 扫描 `--md-dir`，计算每篇文档 SHA-256；
2. 与 manifest 对比，得到新增、修改、删除、未变四类；
3. 未变文档 0 次 Embedding；
4. 修改文档先完成切分 + Embedding，成功后才删除旧块并写入新块；
5. 删除文档只删对应 `doc_name`；
6. 已有 collection 但无 manifest 时，`--sync` 以退出码 2 拒绝，要求先 `--init-manifest`，避免误删或重复计费。

```powershell
# 先看计划，不调用 Embedding、不写 Chroma
python scripts/build_index.py --sync --dry-run --md-dir data/sample_md --collection sample_demo

# 执行增量同步
python scripts/build_index.py --sync --md-dir data/sample_md --collection sample_demo

# 已有 collection 但无 manifest：先生成清单（不改 Chroma），确认后再 sync
python scripts/build_index.py --sync --init-manifest --md-dir data/sample_md --collection sample_demo
```

### 5.6 会话级临时文档

`steelrag/rag/temp_index.py` 在内存中保存上传文档的 chunks 与 embeddings，参与向量召回、BM25/RRF、精排与门控；清空会话后即消失。永久写入是显式二次确认的独立路径，会更新 `data/uploads/<collection>/`、Chroma 与 manifest。

## 6. 钢铁 Benchmark：数据清洗战绩

`batch02` 共 20 份文档：钢铁国标、专利、论文与环评报告。清洗只处理可验证的排版噪声（`(cid)`、目录点线、断行符号、错位表头、伪标题），不做语义改写；清洗后的 Markdown 直接进入切分与建库。

| 指标 | 清洗前（`raw_md`） | 清洗后（`clean_md`） | 变化 |
| --- | ---: | ---: | ---: |
| 文档数 | 20 | 20 | — |
| 总字符数 | 1,826,215 | 1,178,854 | **-35.4%** |
| 伪标题块占比 | 31.0% | 0.0% | -31.0pp |
| 真标题块占比 | 7.1% | 44.3% | +37.2pp |
| 表格碎裂块（`table_split`） | 128 | 29 | -99 |
| 最终入库 | — | **2,826 chunks** | — |

口径：用同一 `splitter` 分别切分 `raw_md` 与 `clean_md`，统计 `pseudo_heading_section` / `heading_section` 策略块占全部块的比例；`table_split` 为超长表格在行边界拆分的块数。清洗后 20 份文档全部入库，`collection.count()` 为 2,826。

## 7. 钢铁 Benchmark：V1 vs V2 量化评测

### 7.1 严格控制变量

- 同一向量库：`steel_batch02`，2,826 chunks，未重建、未修改。
- 同一评测集：`data/eval/steel_eval.json`，24 题（19 道库内 + 5 道库外）。
- 同一召回规模：`top_k=5`。
- V1：单标准号过滤 + 纯向量检索，阈值 **0.45**。
- V2：多标准号分路 + 向量/BM25 RRF + Rerank + 防霸榜，Tier-1 **0.60** / Tier-2 **0.15**。

### 7.2 总体指标对比

| 指标 | V1 基线 | V2 优化 | Δ |
| --- | ---: | ---: | ---: |
| Doc Hit@5 | 100.0% | 100.0% | +0.0pp |
| Full Doc Recall@5 | 84.2% | 100.0% | **+15.8pp** |
| MRR@5 | 1.0000 | 1.0000 | +0.0000 |
| Evidence Keyword Recall@5 | 88.2% | 97.4% | **+9.2pp** |
| In-Domain Pass Rate | 100.0% | 100.0% | +0.0pp |
| OOD Gate Refusal Rate | 0.0% | 100.0% | **+100.0pp** |
| OOD End-to-End Refusal Rate | 100.0% | 100.0% | +0.0pp |
| Answer Keyword Coverage | 86.0% | 97.4% | **+11.4pp** |
| Citation Rate | 100.0% | 100.0% | +0.0pp |
| LLM 调用次数 | 24 | 19 | -5 |
| Rerank 调用次数 | — | 19 | — |
| 平均 embed | 214ms | 259ms | +46ms (+21.4%) |
| 平均 retrieve | 4ms | 568ms | +564ms (+14093.1%) |
| 平均 LLM | 2595ms | 3159ms | +565ms (+21.8%) |
| 平均总耗时 | 2812ms | 3339ms | +527ms (+18.7%) |
| 总墙钟耗时 | 68.2s | 80.5s | +12.4s |
| LLM 费用估算 | ¥0.097026 | ¥0.125073 | +0.028047 (+28.9%) |

注：生成类指标只统计实际调用 LLM 的库内题；V1 为 24 题，V2 为 19 题。V2 的 5 道库外题全部由 Tier-1 拦截，未产生 Prompt 与 LLM 费用。

### 7.3 分题型指标对比

| 题型 | 库内/库外 | FullRecall<br/>V1 → V2 | Evidence<br/>V1 → V2 | AnswerCov<br/>V1 → V2 | 库内Pass<br/>V1 → V2 | OOD 门控<br/>V1 → V2 | 平均总耗时<br/>V1 → V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_standard | 6/0 → 6/0 | 100.0% → 100.0%（+0.0pp） | 100.0% → 100.0%（+0.0pp） | 84.7% → 100.0%（+15.3pp） | 100.0% → 100.0% | — → — | 2691 → 3466 ms（+775ms / +28.8%） |
| multi_doc_compare | 4/0 → 4/0 | 25.0% → 100.0%（+75.0pp） | 50.0% → 87.5%（+37.5pp） | 62.5% → 87.5%（+25.0pp） | 100.0% → 100.0% | — → — | 3868 → 6443 ms（+2574ms / +66.5%） |
| process_patent | 5/0 → 5/0 | 100.0% → 100.0%（+0.0pp） | 95.0% → 100.0%（+5.0pp） | 95.0% → 100.0%（+5.0pp） | 100.0% → 100.0% | — → — | 3119 → 3968 ms（+849ms / +27.2%） |
| safety_eia | 4/0 → 4/0 | 100.0% → 100.0%（+0.0pp） | 100.0% → 100.0%（+0.0pp） | 100.0% → 100.0%（+0.0pp） | 100.0% → 100.0% | — → — | 2619 → 3217 ms（+598ms / +22.8%） |
| ood_refusal | 0/5 → 0/5 | — | — | — | — | 0.0% → 100.0% | 1962 → 174 ms（-1787ms / **-91.1%**） |

注：Doc Hit@5、MRR@5、Citation Rate 在所有题型上 V1/V2 均为 100% / 1.0000 / 100%，未单列。

### 7.4 典型 Bad Case 修复

#### Q07 / Q08：跨版本标准号漏召回 → 多标准号分路召回

| 题 | FullRecall V1 → V2 | AnswerCov V1 → V2 | V1 标准过滤 | V2 标准过滤 | Top-5 文档变化 |
| --- | ---: | ---: | --- | --- | --- |
| Q07 | 0.0% → 100.0% | 75.0% → 100.0% | GB/T 708-2019 | GB/T 708-2019、GB/T 708-2026 | 2019×5 → 2026×3 + 2019×2 |
| Q08 | 0.0% → 100.0% | 75.0% → 100.0% | GB/T 708-2019 | GB/T 708-2019、GB/T 708-2026 | 2019×5 → 2019×2 + 2026×3 |

V1 只取问题中的第一个标准号（2019），Top-5 被 2019 占满；V2 分别召回 2019 与 2026，最终固定为 2019×2 + 2026×3，两题 Full Doc Recall 与 Answer Coverage 均升至 100%。

#### Q01：精确牌号表格行漏召回 → BM25 + RRF + Rerank

| 指标 | V1 | V2 |
| --- | ---: | ---: |
| Full Doc Recall | 100.0% | 100.0% |
| Answer Coverage | 75.0% | **100.0%** |
| 缺失回答关键词 | `515` | 无 |
| 目标行 L1091-1137 | 未召回 | **已召回** |
| Top-1 文档 | GB_T3280-2015_不锈钢冷轧钢板和钢带 | GB_T3280-2015_不锈钢冷轧钢板和钢带 |

V1 的 Top-5 是腐蚀试验表和其他牌号力学表，精确行 L1091-1137 未出现；V2 由 BM25 把 `06Cr19Ni10` / `205` / `515` / `40` 所在行拉入候选，精排后进入 Top-2，回答覆盖率提升到 1.000。

#### Q04：续块合并切掉表头 → 表头感知截断（V2 回归修复）

| 指标 | V1 | V2 修复前 | V2 修复后 |
| --- | ---: | ---: | ---: |
| Answer Coverage | 100.0% | 66.7% | **100.0%** |
| 缺失回答关键词 | 无 | `±0.09` | 无 |
| Full Doc Recall | 100.0% | 100.0% | 100.0% |
| 表格续块合并 | 不做 V2 续块合并 | `combined[-3200:]` 从左侧切掉约 118 字符表头 | 保留表题 + 表头 + 分隔行，再在预算内保留首尾数据行 |

V2 会把 L323-403 的主表块（2,989 字符）与同范围的续块（328 字符）合并为 3,318 字符；修复前直接取末尾 3,200 字符，恰好切掉表3的表题、分隔行和列头，导致 LLM 无法把 `>1.20~1.60 / >1200~1500 / PT.A` 映射到 `±0.09`，Q04 因此从 V1 的 100% 回退到 66.7%。改为表头感知截断后，Q04 回答覆盖率恢复到 100%，缺失关键词 `±0.09` 消失。

#### Q20–Q24：库外题门控 0% → 100% 拦截，平均耗时 -91.1%

| 指标 | V1 | V2 |
| --- | ---: | ---: |
| OOD Gate Refusal Rate | 0.0% | **100.0%** |
| OOD End-to-End Refusal Rate | 100.0% | 100.0% |
| OOD 实际 LLM 调用次数 | 5 | **0** |
| OOD 门控阶段 | 全部 PASS（阈值 0.45） | REJECT_VECTOR×5 |
| OOD Top-1 分数区间 | 0.5116–0.5697 | 0.5121–0.5697 |
| OOD 平均总耗时 | 1962ms | **174ms（-91.1%）** |

V1 的 0.45 阈值低于全部 OOD Top-1（0.5116–0.5697），5 题全部进入 LLM，靠 Prompt 兜底才拒答；V2 用 0.60 的 Tier-1 直接 `REJECT_VECTOR`，5 题全部秒拒，OOD LLM 调用降为 0，端到端拒答仍保持 100%。

### 7.5 结论

V2 把 **Full Doc Recall 从 84.2% 提升到 100%**、**Evidence Recall 从 88.2% 提升到 97.4%**、**Answer Coverage 从 86.0% 提升到 97.4%**、**OOD 门控拒绝率从 0% 提升到 100%**。代价是平均总耗时 **2812ms → 3339ms（+18.7%）**、LLM 费用 **¥0.097 → ¥0.125（+28.9%）**；其中 retrieve 因 BM25/RRF/Rerank 增加约 564ms。这是用少量延迟与费用换取跨版本召回、表格证据完整性与门控确定性的明确取舍。Q04 的表头截断回归已修复，Q09 仍是唯一未满分的库内题。

### 7.6 复现 Benchmark

```powershell
# V1 基线（24 题全链路）
python scripts/evaluate.py --collection steel_batch02 --tag v1_baseline --v1

# V2 优化（24 题全链路）
python scripts/evaluate.py --collection steel_batch02 --tag v2_optimized

# 只测检索与门控，不调用 DeepSeek
python scripts/evaluate.py --collection steel_batch02 --tag v2_retrieval --retrieval-only
```

评测输出写入 `reports/`：JSON 用于逐题复盘，Markdown 用于阅读。仓库只保留不含原文的汇总对比与建库报告；逐题评测明细（含真实语料 180 字预览）已通过 `.gitignore` 排除。完整复现需要自行准备有合法使用权的 `batch02` 语料并建库。当前对比结论见 `reports/v1_vs_v2_comparison.md`；本次 V2 全链路重测（2026-11-26）LLM 费用估算为 **¥0.125073**。

## 8. 目录结构

```text
SteelRAG/
├─ app.py                      # Streamlit 网页 Demo（流式 / 仅检索 / 临时资料）
├─ start_demo.bat              # Windows 一键启动脚本
├─ requirements.txt
├─ requirements-dev.txt        # pytest 等开发依赖
├─ .env.example                # Key 占位模板（.env 不提交）
├─ LICENSE                     # MIT
├─ README.md
├─ docs/
│  └─ assets/                  # README 截图（虚构示例语料）
├─ steelrag/
│  ├─ config.py                # 全局配置、阈值、路径
│  ├─ types.py                 # 共享数据结构（含 rerank_fallback）
│  ├─ cli.py                   # Rich 终端问答（--debug / --retrieval-only）
│  ├─ clients.py               # 硅基流动 / DeepSeek 客户端
│  ├─ ingest/
│  │  ├─ loader.py             # Markdown 加载
│  │  ├─ splitter.py           # 章节 / 表格切分
│  │  ├─ embedder.py           # bge-m3 批量向量化
│  │  └─ pipeline.py           # 全量建库 / manifest / 文档级增量同步
│  └─ rag/
│     ├─ retriever.py          # V1/V2 检索、表头感知截断、RRF
│     ├─ bm25.py               # 纯 Python BM25、内容指纹缓存
│     ├─ temp_index.py         # 会话级临时上传文档索引
│     ├─ reranker.py           # bge-reranker-v2-m3
│     ├─ gate.py               # Tier-1 / Tier-2 门控
│     ├─ prompt.py             # 带引用 Prompt 预算
│     ├─ generator.py          # DeepSeek 生成 / 流式生成
│     └─ engine.py             # 检索 -> 门控 -> 生成 / 懒加载 / 流式编排
├─ tools/                      # 可选上游 PDF 工具，不参与运行期
│  ├─ triage_pdfs.py           # PDF 分诊
│  ├─ convert_pdfs_to_md.py    # MarkItDown / 视觉转稿
│  ├─ preprocess_md.py         # 幂等 Markdown 清洗
│  └─ fetch_baosteel_pdfs.py   # Benchmark 语料获取脚本
├─ scripts/
│  ├─ build_index.py           # 全量建库 / --sync 增量同步
│  ├─ ask.py                   # 命令行问答入口
│  └─ evaluate.py              # 24 题评测
├─ tests/                      # 70 项单元测试（含 AppTest 冒烟）
├─ data/
│  ├─ sample_md/               # 100% 虚构示例语料（随仓库发布）
│  └─ eval/steel_eval.json     # Benchmark 题目与判定元数据
└─ reports/                    # 汇总建库 / 对比报告（逐题评测明细不发布）
```

以下内容被 `.gitignore` 严格忽略，不会进入 Git：

- `.env`、`.env.*`（仅保留 `.env.example`）、`.streamlit/secrets.toml`；
- `data/raw_pdf/`、`data/raw_md/`、`data/clean_md/`、`data/quarantine_md/`、`data/SteelRAG_data/`、`data/chroma/`、`data/uploads/`；
- `reports/` 下的 console / debug / diag / smoke 日志、完整运行报告、逐题评测明细与未列入白名单的 JSON；
- `.venv/`、`__pycache__/`、`.pytest_cache/`、`.ruff_cache/`、`.tmp/`。

## 9. 已知局限

1. **宽泛工艺汇总问法下的数值段精排偏好（Q09）**：V2 已把 Full Doc Recall 从 0 提升到 100%，但精排偏好综述块，未选入含 `3.5%~4%` / `0.6MPa` 的数值块，Answer Coverage 为 50.0%，是当前唯一未满分的库内题。后续可引入 Query Decomposition，把「分别调整哪些参数」拆成数值型子查询，再做分路召回与合并。
2. **上游复杂合并单元格版面仍是启发式解析**：Q04 的续块表头截断已由表头感知截断修复（Answer Coverage 66.7% → 100%），但清洗与切分仍无法完全恢复跨行跨列的版面语义；其他复杂表格仍可能出现列头错位，后续可替换为版面感知表格解析。
3. **永久上传会改变当前 collection**：网页端勾选“永久加入当前知识库”并二次确认后，会写入 `data/uploads/<collection>/`、更新 Chroma 与 manifest；对 `steel_batch02` 永久写入会改变 2,826 块评测基线，界面会醒目提示，建议使用默认临时结合或新建 collection。
4. **临时资料只保留在本次会话**：网页端临时上传仅支持 `.md` / `.txt`（UTF-8），不会调用 MarkItDown 或 `preprocess_md.py`，也不会写入 Chroma 与硬盘；刷新/清空后需重新上传。
5. **门控阈值依赖领域校准**：Tier-1 `0.60` / Tier-2 `0.15` 来自钢铁 Benchmark。换领域后直接照搬可能过度拒答或放过库外问题，应使用本领域库内/库外样本重新校准。
6. **示例语料只验证流程，不验证效果**：`data/sample_md/` 是 3 份虚构短文档，用于确认建库、检索、引用与门控能跑通；它不能代表真实语料的检索质量。

## 10. 后续路线图

- **检索层**：加入 Query Decomposition 与数值感知精排，缓解 Q09 类「综述块挤掉数值块」问题。
- **解析层**：用版面感知表格解析替换复杂合并单元格的启发式清洗，进一步降低 Q04 类表格列头错位风险。
- **工程层**：在 manifest 中记录切分配置版本，支持切分策略变更后的自动重建；为永久上传增加文档级删除/回滚入口。
- **评测层**：提供领域无关的评测模板，让用户用自己的库内/库外问题快速校准门控阈值。

## 11. 数据版权与许可

- 代码以 **MIT License** 发布，见 `LICENSE`。
- 仓库**不包含**任何真实国标、专利、论文、环评报告的原文件或转换后全文。`data/sample_md/` 为 100% 虚构原创示例；`data/eval/steel_eval.json` 只保留 Benchmark 题目、期望文档名与判定关键词；`reports/` 只保留汇总指标与对比结论，逐题评测明细（含原文预览）、调试日志与完整原文导出均被 `.gitignore` 排除。
- 如需使用真实行业语料，请自行确认授权范围，并遵守所在地区法律与数据来源许可。仓库中的钢铁 Benchmark 数字仅用于方法论演示，不构成对任何标准文本的再分发。
- 调用硅基流动、DeepSeek 等服务时，请遵守对应服务条款与计费规则。

---

数据与结论来源：`reports/batch02_build_report.json`、`reports/v1_vs_v2_comparison.md`。评测集与 Chroma collection 在对比过程中未修改；逐题评测明细因含真实语料预览未随仓库发布。
