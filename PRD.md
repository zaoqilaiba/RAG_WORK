# PRD：企业级向量检索与 RAG 坐席助手

- 版本：1.0
- 日期：2026-12-01
- 项目目录：`d:/ProgramData/uv/rag_work`
- 状态：已根据需求访谈确认，可作为实现依据

## 1. 背景与目标

Apex Card Services 的客服坐席需要快速回答信用卡政策、费用、争议处理、权益规则等问题。当前依赖静态 PDF 和旧版知识库人工搜索，平均处理时长较长。

本项目目标是实现一个面向信用卡客服坐席的向量检索与 RAG 引擎，完成：

1. 将知识库文档写入 PostgreSQL + pgvector，并构建可调优的向量索引。
2. 实现稠密检索与稀疏检索结合的混合检索，并加入重排序阶段。
3. 使用给定评测集对 Baseline 与 Enhanced 方案做定量对比。
4. 按工程规范交付可复现仓库、一键运行脚本、评估报告和架构路线图。

## 2. 需求范围

### 2.1 本期实现

- 4 个核心任务：
  - 数据写入流水线与向量存储。
  - 高级混合检索与重排序流水线。
  - 定量评估与数据呈现。
  - 战略架构路线图。
- 提交清单：
  - `README.md`
  - `src/`
  - `data/`
  - `reports/results.md`
  - `docs/roadmap.md`
  - `Makefile` 与 `run.ps1`
- 轻量 FastAPI `/api/v1/search` 接口。

### 2.2 本期不实现

- Apache Iceberg 向量检索。
- GraphRAG / 知识图谱遍历。
- 完整 Docker 化应用与 OpenAPI 部署编排。
- LLM-as-a-Judge 自动化评估。
- Redis 缓存、鉴权、多租户、PII 脱敏流水线。
- 外部 Embedding / Rerank API。

## 3. 用户与使用场景

### 3.1 主要用户

- 客服坐席：输入自然语言问题，获取简洁答案与证据文档。
- 评估人员：运行一键脚本，查看 Baseline 与 Enhanced 的检索效果对比。
- 工程评审人员：检查代码结构、类型安全、配置管理、可复现性和架构路线图。

### 3.2 核心场景

1. 坐席输入问题，例如“How many days do I have to request a 0% intro balance transfer on Apex Platinum?”。
2. 系统将问题向量化。
3. 系统并行执行 dense 检索与 sparse 检索。
4. 系统融合两路候选结果。
5. 重排序器对候选集重排。
6. 系统调用 DeepSeek 基于证据生成回答，失败时回退抽取式回答，并返回命中的 `doc_id`。

## 4. 数据与输入

### 4.1 原始数据

当前项目根目录已有：

- `kb_documents.json`：150 条知识库文档。
- `eval_queries.json`：30 条评测查询，包含 `relevant_doc_ids` 与 `gold_response`。
- `AI Engineer 技术评估.pdf`：需求来源文档。

### 4.2 仓库内数据目录

为对齐 PDF 中的 `/data` 路径，实现时在项目内创建：

```text
data/
  kb_documents.json
  eval_queries.json
```

根目录原始文件保留不动；`data/` 中的文件作为权威运行输入。

### 4.3 文档字段

每条知识库文档包含：

- `doc_id`
- `title`
- `category`
- `card_tier`
- `effective_year`
- `content`

每条评测查询包含：

- `query_id`
- `query`
- `relevant_doc_ids`
- `gold_response`

## 5. 技术架构

### 5.1 总体架构

```text
CLI / FastAPI
      |
      v
LangGraph 检索工作流
      |
      +-- Embedding 节点
      +-- Dense 检索节点
      +-- Sparse 检索节点
      +-- RRF 融合节点
      +-- Rerank 节点
      +-- 答案构建节点
      |
      v
PostgreSQL + pgvector
```

导入与检索分为两个独立 LangGraph 工作流：

```text
ingestion_graph:
load -> validate -> embed -> upsert -> create_index -> report

retrieval_graph:
embed_query -> dense_retrieve -> sparse_retrieve -> rrf_fuse -> rerank -> build_answer
```

两个 graph 均不启用 checkpointer，每次调用传入内存 state。评测脚本直接调用 graph，不做跨会话记忆。

### 5.2 技术栈

| 层次 | 技术 |
|---|---|
| Python | 3.12.13，使用 `D:/ProgramFiles/anaconda3/envs/pytorch-gpu/python.exe` |
| 依赖管理 | `uv`、`pyproject.toml`、`uv.lock` |
| 工作流编排 | LangGraph |
| API | FastAPI、uvicorn |
| ORM | SQLAlchemy 2.0 async |
| 数据库驱动 | asyncpg |
| 数据库 | PostgreSQL 16 + pgvector |
| Embedding | `BAAI/bge-large-en-v1.5`，1024 维 |
| Reranker | 本地 `BAAI/bge-reranker-v2-m3` |
| 模型运行时 | sentence-transformers + FlagEmbedding |
| 配置 | pydantic-settings |
| 测试 | pytest |
| 静态检查 | ruff |
| 可视化 | matplotlib 或 pandas + matplotlib |

### 5.3 模型约定

- 不使用 BGE-M3。
- Embedding 模型下载到：

```text
D:/study/model/ai_models/embedding/BAAI/bge-large-en-v1.5
```

- Reranker 使用已有本地路径：

```text
D:/study/model/ai_models/rerank/BAAI/bge-reranker-v2-m3
```

- 优先使用 CUDA `fp16` 推理，失败时回退 CPU。
- Embedding 与 Reranker 按需加载，不同时常驻显存。

### 5.4 数据库约定

Docker Compose 服务：

```text
pgvector/pgvector:pg16
```

主表 `documents`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | `Integer` / `BigInteger` | 主键 |
| `doc_id` | `String` | 原始文档 ID，唯一 |
| `title` | `Text` | 标题 |
| `category` | `Text` | 分类 |
| `card_tier` | `Text` | 卡等级 |
| `effective_year` | `Text` | 生效年份 |
| `content` | `Text` | 正文 |
| `embedding` | `Vector(1024)` | BGE-large dense 向量 |
| `search_vector` | `TSVECTOR` | PostgreSQL 全文检索向量 |
| `metadata_` | `JSONB` | 额外元数据 |

索引：

- `embedding`：HNSW，`vector_cosine_ops`，`m=16`，`ef_construction=64`。
- `search_vector`：GIN。
- `ef_search` 在评测中扫描 `40 / 80 / 120`。

## 6. 功能需求

### FR-1：配置管理

系统必须使用 `pydantic-settings` 集中管理配置，包括：

- 数据库连接信息。
- 模型路径。
- 检索参数。
- 评测参数。
- 日志级别。

### FR-2：数据导入工作流

导入工作流必须：

1. 读取 `data/kb_documents.json`。
2. 校验必填字段和 `doc_id` 唯一性。
3. 生成 dense embedding。
4. 构造 `tsvector`。
5. Upsert 到 `documents` 表。
6. 创建或确认 HNSW 与 GIN 索引。
7. 输出导入统计。

### FR-3：检索工作流

检索工作流必须：

1. 对 query 生成 dense embedding。
2. 从 pgvector 召回 Top-50 dense 候选。
3. 从 `tsvector` 召回 Top-50 sparse 候选。
4. 使用 RRF 融合，公式：

```text
score(d) = Σ 1 / (k + rank_i(d))
```

其中 `k=60`。

5. 取融合后 Top-30 交给 reranker。
6. Reranker 输出 Top-10。
7. 调用 DeepSeek 生成答案，失败时回退抽取式答案，并附命中 `doc_id`。

### FR-4：Baseline 检索

Baseline 必须是朴素 dense-only 向量检索：

- 不使用 `tsvector`。
- 不使用 RRF。
- 不使用 reranker。
- 使用同一评测集和同一指标口径。

### FR-5：Enhanced 检索

Enhanced 必须是完整流水线：

```text
dense + tsvector -> RRF -> reranker -> answer
```

### FR-6：分块策略对比

系统必须对比两类分块策略：

1. 固定滑动窗口分块。
2. 语义 / 层级分块，按 `policy_code`、`category`、`card_tier` 等字段聚合。

约束：

- 原始 150 条 `documents` 是权威评测单元。
- 分块变体命中后必须映射回其来源 `doc_id` 集合。
- 不修改 `eval_queries.json` 中的 gold labels。

### FR-7：定量评估

评测指标：

- Recall@5
- Recall@10
- Precision@5
- Precision@10
- MRR
- nDCG@5
- nDCG@10
- P50 / P95 检索延迟

延迟口径：

- 索引检索延迟目标为 P95 < 100ms。
- 端到端流水线延迟单独报告，包含 embedding 与 rerank 时间。

### FR-8：评估报告

`reports/results.md` 必须包含：

- Baseline vs Enhanced 表格。
- 分块策略对比表格。
- HNSW `ef_search` 调参表格。
- 至少一张可视化对比图。
- 结论与分析。

### FR-9：API

提供轻量 FastAPI 接口：

```text
GET  /healthz
POST /api/v1/search
```

请求示例：

```json
{
  "query": "What is the balance transfer fee for Everyday Freedom?",
  "top_k": 5
}
```

响应示例：

```json
{
  "answer": "...",
  "evidence": [
    {
      "doc_id": "DOC-0003",
      "title": "...",
      "score": 0.91
    }
  ],
  "latency_ms": {
    "retrieval": 12.4,
    "rerank": 86.1,
    "total": 104.7
  }
}
```

### FR-10：一键运行

必须提供：

- `Makefile`：满足 PDF 交付要求。
- `run.ps1`：本机实际一键运行入口，因为当前机器没有 `make`。

命令至少覆盖：

```text
setup
db-up
db-down
ingest
index
eval
api
all
```

## 7. 代码结构

```text
rag_work/
  PRD.md
  README.md
  pyproject.toml
  uv.lock
  docker-compose.yml
  Makefile
  run.ps1
  data/
    kb_documents.json
    eval_queries.json
  docs/
    roadmap.md
  reports/
    results.md
    figures/
  src/
    __init__.py
    config.py
    db/
      __init__.py
      base.py
      models.py
      session.py
      repository.py
    ingestion/
      __init__.py
      graph.py
      nodes.py
      schemas.py
    retrieval/
      __init__.py
      graph.py
      nodes.py
      fusion.py
      schemas.py
    models/
      __init__.py
      embedding.py
      reranker.py
    eval/
      __init__.py
      runner.py
      metrics.py
      report.py
      chunking.py
    api/
      __init__.py
      app.py
      schemas.py
    cli/
      __init__.py
      main.py
  tests/
    test_config.py
    test_ingestion.py
    test_retrieval.py
    test_metrics.py
```

## 8. 非功能需求

- 使用 type hints。
- 遵循 PEP 8，通过 `ruff check`。
- 核心函数包含 docstrings。
- 对配置错误、模型加载失败、数据库连接失败做清晰异常处理。
- 检索不依赖外部 API Key；DeepSeek 生成需配置 `DEEPSEEK_API_KEY`。
- 所有路径可通过配置覆盖。
- `uv.lock` 锁定依赖版本。
- Windows / PowerShell 环境必须可直接运行。
- Docker Compose 必须可重复启动和销毁。
- 报告中的数字必须来自实际运行，不手写虚构结果。

## 9. 战略路线图内容

`docs/roadmap.md` 必须讨论：

1. 从 150 条扩展到 10,000,000 条记录的分区、索引、批量导入和读写分离策略。
2. 实时政策更新的增量索引策略。
3. Redis 高频查询缓存与失效策略。
4. 金融级 RAG 的 PII 防护、访问控制、审计日志和数据血缘。
5. 后续可接入的加分项：Iceberg、GraphRAG、完整容器化、LLM-as-a-Judge。

## 10. 验收标准

1. 从干净状态执行 `./run.ps1 all` 可完成依赖检查、数据库启动、数据导入、索引创建、评估和报告生成。
2. `documents` 表导入 150 条文档，且 `doc_id` 无重复。
3. `embedding` 上存在 HNSW 索引，`search_vector` 上存在 GIN 索引。
4. `reports/results.md` 包含真实评测结果、表格、图表和分析。
5. Baseline 与 Enhanced 使用同一评测集和同一指标口径。
6. 检索延迟报告包含 P50 / P95；索引检索 P95 目标小于 100ms。
7. `pytest` 全部通过。
8. `ruff check` 无错误。
9. FastAPI `/api/v1/search` 可返回答案、证据文档和延迟信息。
10. 仓库包含 PRD、README、src、data、reports、docs、Makefile、run.ps1。

## 11. 风险与应对

| 风险 | 应对 |
|---|---|
| bge-large 下载较大 | 使用本地模型目录，下载一次后复用 |
| 6GB 显存不足以同时加载两个模型 | 分阶段加载，不同时常驻 |
| `nlp` conda 环境 torch 导入失败 | 使用已验证的 `pytorch-gpu` 环境 |
| pgvector 版本差异 | 固定 `pgvector/pgvector:pg16` 镜像 |
| `tsvector` 对英文 tokenization 敏感 | 使用 `english` 配置并记录限制 |
| Rerank 可能提升有限 | 如实报告结果，不做虚构提升 |
| 分块变体改变召回单元 | 全部映射回原始 `doc_id`，评测标签不变 |

## 12. 决策记录

以下决策来自需求访谈，后续实现不得擅自变更：

- 不使用 BGE-M3。
- 检索阶段不使用外部 API Key；DeepSeek 生成需要 `DEEPSEEK_API_KEY`，缺失时回退抽取式。
- 使用 LangGraph。
- 工作流拆分为导入与检索两个 graph。
- 使用 SQLAlchemy ORM，2.0 async + asyncpg。
- Hybrid Search 是 dense + tsvector 两路。
- 不启用 LangGraph checkpointer。
- 评测放在 graph 外。
- 使用 `pytorch-gpu` conda 环境中的 CUDA torch。
- 使用 `uv pip install --python <pytorch-gpu python> ...` 安装依赖。
- 先本地交付，不执行 `git push`。
