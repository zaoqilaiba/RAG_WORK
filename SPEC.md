# Technical Specification：企业级向量检索与 RAG 坐席助手

- 版本：1.0
- 日期：2026-12-01
- 关联文档：`PRD.md`
- 实现状态：待实现

## 1. 文档目的

本 SPEC 定义 `PRD.md` 中确认需求的技术实现方式，包括模块边界、配置、数据模型、工作流节点、检索算法、评测口径、API 契约、命令入口和测试要求。

实现必须以本 SPEC 为准；任何变更需先更新 `PRD.md` 与 `SPEC.md`。

## 2. 术语

| 术语 | 含义 |
|---|---|
| Dense Retrieval | 使用 BGE-large 生成的 1024 维向量，在 pgvector 中做近似最近邻检索 |
| Sparse Retrieval | 使用 PostgreSQL `tsvector` 与 `plainto_tsquery` 做全文检索 |
| Hybrid Search | Dense Retrieval + Sparse Retrieval 两路召回 |
| RRF | Reciprocal Rank Fusion，倒数排名融合 |
| Rerank | 使用 bge-reranker-v2-m3 对融合后的候选做二次排序 |
| Graph | LangGraph 状态图工作流 |
| Source Doc | `kb_documents.json` 中的原始 150 条文档，是评测标签的权威单元 |

## 3. 系统边界

### 3.1 输入

- `data/kb_documents.json`
- `data/eval_queries.json`
- 本地模型目录：
  - `D:/study/model/ai_models/embedding/BAAI/bge-large-en-v1.5`
  - `D:/study/model/ai_models/rerank/BAAI/bge-reranker-v2-m3`

### 3.2 输出

- PostgreSQL 中的文档、向量、全文检索索引。
- `reports/results.md`。
- `reports/figures/` 下的可视化图表。
- `docs/roadmap.md`。
- FastAPI 接口和 CLI 入口。

### 3.3 明确排除

- BGE-M3。
- 检索模型外部 API Key；DeepSeek 生成除外。
- LangGraph checkpointer。
- Redis。
- LLM 生成答案。
- GraphRAG、Iceberg、LLM-as-a-Judge、完整容器化加分项。

## 4. 运行环境规范

### 4.1 Python 解释器

唯一项目解释器：

```text
D:/ProgramFiles/anaconda3/envs/pytorch-gpu/python.exe
```

动态验证结果：

- Python 3.12.13
- torch 2.12.1+cu126
- CUDA available: true
- Device: NVIDIA GeForce RTX 4050 Laptop GPU

不得使用 `D:/ProgramFiles/anaconda3/envs/nlp/python.exe`，其 torch 导入失败。

### 4.2 依赖安装方式

使用 `uv pip install --python <pytorch-gpu python> ...`，不得新建不含 CUDA torch 的虚拟环境。

依赖安装后必须生成或更新 `uv.lock`。

### 4.3 核心依赖

```text
langgraph
fastapi
uvicorn[standard]
sqlalchemy[asyncio]>=2.0
asyncpg
pgvector
sentence-transformers
FlagEmbedding
pydantic-settings
pytest
ruff
matplotlib
pandas
```

不得在项目内替换已有 CUDA torch。

## 5. 配置规范

配置由 `src/config.py` 定义，使用 `pydantic-settings`，支持 `.env` 与环境变量。

### 5.1 配置字段

| 字段 | 类型 | 默认值 | 说明 |
|---|---|---:|---|
| `APP_ENV` | str | `local` | 运行环境 |
| `LOG_LEVEL` | str | `INFO` | 日志级别 |
| `DATABASE_URL` | str | 由分项拼接 | SQLAlchemy async URL |
| `DB_HOST` | str | `127.0.0.1` | 数据库主机 |
| `DB_PORT` | int | `5432` | 数据库端口 |
| `DB_USER` | str | `postgres` | 数据库用户 |
| `DB_PASSWORD` | str | `postgres` | 数据库密码 |
| `DB_NAME` | str | `rag_work` | 数据库名 |
| `DATA_DIR` | Path | `data` | 数据目录 |
| `KB_DOCUMENTS_FILE` | Path | `data/kb_documents.json` | 知识库文件 |
| `EVAL_QUERIES_FILE` | Path | `data/eval_queries.json` | 查询文件 |
| `RESULTS_DIR` | Path | `reports` | 报告目录 |
| `FIGURES_DIR` | Path | `reports/figures` | 图表目录 |
| `EMBEDDING_MODEL_PATH` | Path | `D:/study/model/ai_models/embedding/BAAI/bge-large-en-v1.5` | Embedding 模型 |
| `RERANKER_MODEL_PATH` | Path | `D:/study/model/ai_models/rerank/BAAI/bge-reranker-v2-m3` | Reranker 模型 |
| `EMBEDDING_DEVICE` | str | `auto` | `auto` / `cuda` / `cpu` |
| `RERANKER_DEVICE` | str | `auto` | `auto` / `cuda` / `cpu` |
| `RERANKER_NORMALIZE` | bool | `true` | 是否对 reranker 分数做 Sigmoid 归一化 |
| `USE_FP16` | bool | `true` | CUDA 下启用 fp16 |
| `EMBEDDING_BATCH_SIZE` | int | `16` | Embedding 批大小 |
| `RERANK_BATCH_SIZE` | int | `16` | Rerank 批大小 |
| `MAX_SEQ_LENGTH` | int | `512` | 最大 token 长度 |
| `DENSE_TOP_K` | int | `50` | Dense 召回数 |
| `SPARSE_TOP_K` | int | `50` | Sparse 召回数 |
| `FUSED_TOP_K` | int | `15` | RRF 后交给 reranker 的数量 |
| `FINAL_TOP_K` | int | `10` | 最终输出数量 |
| `RRF_K` | int | `60` | RRF 平滑常数 |
| `RERANK_MAX_TOPK` | int | `10` | 动态断崖最多保留数量 |
| `RERANK_MIN_TOPK` | int | `3` | 动态断崖最少保留数量 |
| `RERANK_GAP_RATIO` | float | `0.2` | 相邻分数相对下降阈值 |
| `RERANK_GAP_ABS` | float | `0.2` | 相邻分数绝对下降阈值 |
| `HNSW_M` | int | `16` | HNSW m |
| `HNSW_EF_CONSTRUCTION` | int | `64` | HNSW ef_construction |
| `EF_SEARCH_VALUES` | list[int] | `[40, 80, 120]` | ef_search 扫描值 |
| `USE_DEEPSEEK_ANSWER` | bool | `true` | 是否启用 DeepSeek 生成 |
| `DEEPSEEK_API_KEY` | str \| None | `None` | DeepSeek API Key |
| `DEEPSEEK_BASE_URL` | str | `https://api.deepseek.com/v1` | DeepSeek OpenAI 兼容地址 |
| `DEEPSEEK_MODEL` | str | `deepseek-chat` | DeepSeek 生成模型 |
| `DEEPSEEK_TEMPERATURE` | float | `0.2` | 生成温度 |
| `DEEPSEEK_MAX_TOKENS` | int | `400` | 最大生成 token |
| `DEEPSEEK_TIMEOUT_SECONDS` | int | `60` | API 超时时间 |

### 5.2 配置约束

- `DENSE_TOP_K >= FINAL_TOP_K`
- `SPARSE_TOP_K >= FINAL_TOP_K`
- `FUSED_TOP_K >= FINAL_TOP_K`
- `1 <= top_k <= FINAL_TOP_K`
- 模型路径不存在时启动失败并报 `ModelPathNotFound`。

## 6. 数据模型

### 6.1 `documents` 主表

| 字段 | 类型 | 约束 |
|---|---|---|
| `id` | `Integer` | 主键，自增 |
| `doc_id` | `String(32)` | 唯一、非空 |
| `title` | `Text` | 非空 |
| `category` | `Text` | 非空 |
| `card_tier` | `Text` | 非空 |
| `effective_year` | `String(8)` | 非空 |
| `content` | `Text` | 非空 |
| `embedding` | `Vector(1024)` | 非空 |
| `search_vector` | `TSVECTOR` | 非空 |
| `metadata_` | `JSONB` | 可空 |
| `created_at` | `DateTime` | 自动写入 |
| `updated_at` | `DateTime` | 自动更新 |

`search_vector` 生成规则：

```sql
to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
```

### 6.2 `chunk_variants` 辅助表

仅用于分块策略对比，不作为主评测标签来源。

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | `Integer` | 主键 |
| `variant` | `String(32)` | `original` / `fixed_window` / `hierarchical` |
| `chunk_id` | `String(64)` | 分块唯一 ID |
| `source_doc_ids` | `JSONB` | 来源原始 `doc_id` 列表 |
| `text` | `Text` | 分块文本 |
| `embedding` | `Vector(1024)` | 分块向量 |
| `search_vector` | `TSVECTOR` | 分块全文检索向量 |
| `meta` | `JSONB` | 窗口大小、overlap、group key 等 |

### 6.2b Parent-child 辅助表

| 表 | 关键字段 | 说明 |
|---|---|---|
| `chunk_parents` | `parent_id`、`group_key`、`text`、`embedding`、`source_doc_ids` | 按 `policy_code|category` 聚合的父块 |
| `chunk_children` | `child_id`、`parent_id`、`text`、`embedding`、`search_vector`、`source_doc_ids`、`section_type` | 父块下的固定窗口子块，用于精确召回 |

### 6.3 索引

```sql
CREATE INDEX idx_documents_embedding_hnsw
ON documents USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_documents_search_vector_gin
ON documents USING gin (search_vector);
```

索引创建必须幂等。

## 7. 模块规范

### 7.1 目录

```text
src/
  config.py
  db/
  ingestion/
  retrieval/
  models/
  eval/
  api/
  cli/
tests/
```

### 7.2 模块职责

| 模块 | 职责 |
|---|---|
| `src/config.py` | 配置加载与校验 |
| `src/db` | SQLAlchemy engine、session、ORM 模型、repository |
| `src/models` | Embedding 与 Reranker 封装 |
| `src/ingestion` | 导入 LangGraph 与节点 |
| `src/retrieval` | 检索 LangGraph、节点、融合逻辑 |
| `src/eval` | Baseline/Enhanced 运行、指标、报告、分块对比 |
| `src/api` | FastAPI app 与请求/响应模型 |
| `src/cli` | 命令入口 |

## 8. 导入工作流规范

### 8.1 Graph 名称

```text
ingestion_graph
```

### 8.2 State

```python
class IngestionState(TypedDict):
    source_path: str
    raw_documents: list[dict]
    validated_documents: list[KnowledgeDocument]
    embeddings: list[list[float]]
    errors: list[str]
    stats: dict
```

### 8.3 节点

| 节点 | 输入 | 输出 | 失败行为 |
|---|---|---|---|
| `load_documents` | `source_path` | `raw_documents` | 抛出 `DatasetLoadError` |
| `validate_documents` | `raw_documents` | `validated_documents` | 重复 `doc_id` 抛出 `ValidationError` |
| `embed_documents` | `validated_documents` | `embeddings` | 抛出 `EmbeddingError` |
| `upsert_documents` | documents + embeddings | 写入数据库 | 抛出 `DatabaseWriteError` |
| `create_indexes` | 无 | 确认索引存在 | 抛出 `IndexCreationError` |
| `report_ingestion` | state | `stats` | 不失败 |

### 8.4 验收

- 导入记录数必须为 150。
- 重复导入后仍为 150 条，不产生重复 `doc_id`。
- 每条记录的 `embedding` 维度为 1024。
- `search_vector` 非空。

## 9. 检索引擎规范

### 9.1 Graph 名称

```text
retrieval_graph
```

### 9.2 State

```python
class RetrievalState(TypedDict):
    query: str
    top_k: int
    query_embedding: list[float]
    dense_candidates: list[Candidate]
    sparse_candidates: list[Candidate]
    fused_candidates: list[Candidate]
    reranked_candidates: list[Candidate]
    answer: str
    evidence: list[Evidence]
    latency_ms: dict[str, float]
    errors: list[str]
```

### 9.3 Candidate 结构

```python
class Candidate(BaseModel):
    doc_id: str
    title: str
    content: str
    score: float
    source: Literal["dense", "sparse", "rrf", "rerank"]
    rank: int | None = None
```

### 9.4 节点

| 节点 | 说明 |
|---|---|
| `embed_query` | 对 query 生成 1024 维 dense 向量 |
| `child_dense_retrieve` | 在 `chunk_children` 上执行 `ORDER BY embedding <=> :q LIMIT DENSE_TOP_K` |
| `child_sparse_retrieve` | 在 `chunk_children` 上执行 `tsvector @@ plainto_tsquery`，按 `ts_rank` 排序 |
| `child_rrf_fuse` | 融合 child dense 与 child sparse 排名 |
| `child_rerank` | 输入 `(query, child_text)` pair，输出 rerank score |
| `parent_expand` | 将 reranked children 映射到 parent，并展开为原始 `doc_id` |
| `generate_answer` | 调用 DeepSeek 基于 reranked candidates 生成答案，失败时返回空字符串 |
| `build_answer` | 优先使用 DeepSeek 答案，否则生成抽取式答案，并组装 evidence |

### 9.5 RRF 算法

```text
score(d) = Σ over channels 1 / (RRF_K + rank_channel(d))
```

- 未出现在某路结果中的文档得分为 0。
- 同一 `doc_id` 只保留一条融合候选。
- 融合后按 score 降序取 `FUSED_TOP_K=30`。

### 9.6 Rerank 算法

- 输入：`query` 与候选 `title + content`。
- 模型：`bge-reranker-v2-m3`。
- 输出：Sigmoid 归一化到 `[0, 1]` 的单标量相关性分数。
- 排序后在 `RERANK_MIN_TOPK` 与 `RERANK_MAX_TOPK` 之间扫描断崖：
  - 绝对下降：`score[i-1] - score[i] >= RERANK_GAP_ABS`；
  - 相对下降：`(score[i-1] - score[i]) / score[i-1] >= RERANK_GAP_RATIO`；
  - 任一条件触发即在该位置截断；未触发则保留到 `RERANK_MAX_TOPK`。
- parent expand 后仍按 `FINAL_TOP_K=10` 输出原始文档级候选。

### 9.7 答案构建

默认使用 DeepSeek `deepseek-chat` 生成答案；未配置 `DEEPSEEK_API_KEY` 或调用失败时，回退到抽取式答案。回退生成规则：

1. 取 rerank Top-1/Top-2 文档。
2. 从 `content` 中优先抽取包含 query 数字、费用、天数、限额、 APR 等关键词的句子。
3. 若无显式关键词匹配，取 Top-1 文档标题与正文摘要。
4. 答案末尾附证据 `doc_id` 列表。
5. 不得生成文档中不存在的数值或政策结论。

## 10. Baseline 与 Enhanced

### 10.1 Baseline

```text
query -> embed -> pgvector dense top-K
```

不使用：

- `tsvector`
- RRF
- reranker

### 10.2 Enhanced

```text
query -> embed -> dense + tsvector -> RRF -> reranker -> answer
```

两套方案必须使用同一 `eval_queries.json`。

## 11. 分块策略对比规范

### 11.1 变体

| 变体 | 规则 |
|---|---|
| `original` | 原始 150 条文档 |
| `fixed_window` | 固定窗口切分，建议 `window=160 tokens`，`overlap=40 tokens` |
| `hierarchical` | 按 `policy_code`、`category`、`card_tier` 聚合形成父块 |
| `parent_child_dense` | parent 按 `policy_code`、`category` 聚合，child 用固定窗口；child dense 命中后聚合到 parent |
| `parent_child_hybrid_rerank_full` | child dense + child tsvector + RRF + parent 聚合 + 完整 parent rerank |
| `parent_child_hybrid_rerank_summary` | child dense + child tsvector + RRF + parent 聚合 + best child 与 parent 精简摘要 rerank |

### 11.2 标签映射

- 所有变体块必须记录 `source_doc_ids`。
- 评测时，命中块展开为其来源 `doc_id` 集合。
- Recall/Precision/nDCG/MRR 均基于展开后的 `doc_id` 集合计算。
- 不得修改 `relevant_doc_ids`。

## 12. 评测规范

### 12.1 指标

```text
Recall@K = |Relevant ∩ TopK| / |Relevant|

Precision@K = |Relevant ∩ TopK| / K

MRR = mean(1 / rank_first_relevant)

DCG@K = Σ rel_i / log2(i + 1)
nDCG@K = DCG@K / IDCG@K
```

本数据集中 `rel_i` 为二值：命中 `relevant_doc_ids` 记 1，否则 0。

### 12.2 K 值

必须报告：

- `K=5`
- `K=10`

### 12.3 延迟

分别报告：

| 指标 | 含义 |
|---|---|
| `retrieval_p50_ms` | Dense + Sparse + RRF 的 P50 |
| `retrieval_p95_ms` | Dense + Sparse + RRF 的 P95 |
| `end_to_end_p50_ms` | Embedding + Retrieval + Rerank + Answer 的 P50 |
| `end_to_end_p95_ms` | Embedding + Retrieval + Rerank + Answer 的 P95 |

目标：

- 索引检索 P95 < 100ms。
- 端到端延迟如实报告，不作为 HNSW 调参目标。

### 12.4 HNSW 调参

对 `ef_search = 40 / 80 / 120` 分别运行评测，记录：

- Recall@10
- nDCG@10
- retrieval_p50_ms
- retrieval_p95_ms

## 13. API 规范

### 13.1 健康检查

```text
GET /healthz
```

响应：

```json
{
  "status": "ok"
}
```

### 13.2 搜索

```text
POST /api/v1/search
```

请求：

```json
{
  "query": "What is the balance transfer fee for Everyday Freedom?",
  "top_k": 5
}
```

约束：

- `query` 非空。
- `1 <= top_k <= FINAL_TOP_K`。

响应：

```json
{
  "answer": "The balance transfer fee for Apex Everyday Freedom is 3% or $5 minimum.",
  "evidence": [
    {
      "doc_id": "DOC-0003",
      "title": "Apex Everyday Freedom - 0% Intro APR Terms (2024)",
      "score": 0.92
    }
  ],
  "latency_ms": {
    "retrieval": 12.4,
    "rerank": 86.1,
    "total": 104.7
  }
}
```

### 13.3 错误

| 场景 | HTTP |
|---|---:|
| 参数校验失败 | 422 |
| 模型加载失败 | 500 |
| 数据库不可用 | 503 |
| 检索内部错误 | 500 |

## 14. CLI 与一键运行

### 14.1 CLI

```text
python -m src.cli.main setup
python -m src.cli.main db-up
python -m src.cli.main db-down
python -m src.cli.main ingest
python -m src.cli.main index
python -m src.cli.main eval
python -m src.cli.main api
python -m src.cli.main all
```

### 14.2 `run.ps1`

`run.ps1` 必须：

1. 使用 `D:/ProgramFiles/anaconda3/envs/pytorch-gpu/python.exe`。
2. 设置 UTF-8 输出。
3. 支持参数 `setup|db-up|db-down|ingest|index|eval|api|all`。
4. 无参数时执行 `all`。
5. 任一命令失败时退出非零码。

### 14.3 `Makefile`

`Makefile` 提供同名 target，满足 PDF 交付要求。本机没有 `make`，因此实际验收以 `run.ps1` 为准。

## 15. 报告规范

`reports/results.md` 必须包含：

1. 实验设置。
2. Baseline vs Enhanced 指标表。
3. HNSW `ef_search` 调参表。
4. 分块策略对比表。
5. 延迟对比表。
6. 至少一张柱状图或折线图。
7. 结论与限制。

报告中的数字必须由评测脚本生成，不得手写。

## 16. 错误处理

自定义异常：

| 异常 | 场景 |
|---|---|
| `ConfigError` | 配置缺失或非法 |
| `DatasetLoadError` | 数据文件读取失败 |
| `ValidationError` | 数据校验失败 |
| `ModelPathNotFound` | 模型路径不存在 |
| `EmbeddingError` | 向量化失败 |
| `RerankError` | 重排序失败 |
| `DatabaseError` | 数据库连接或查询失败 |
| `RetrievalError` | 检索流程异常 |

异常处理要求：

- CLI 输出清晰错误信息和退出码。
- API 返回结构化错误。
- 日志包含出错节点名和关键上下文，不打印密码。

## 17. 测试规范

### 17.1 单元测试

必须覆盖：

- 配置默认值与约束校验。
- 文档字段校验与重复 `doc_id` 检测。
- RRF 融合排序正确性。
- Recall、Precision、MRR、nDCG 计算正确性。
- 分块到原始 `doc_id` 的映射。
- API 参数校验。

### 17.2 集成测试

可选但建议：

- Docker Compose 启动后建表。
- 导入 150 条文档。
- 执行一次 dense + sparse 检索。
- 调用一次 `/api/v1/search`。

### 17.3 静态检查

```text
ruff check src tests
```

必须无错误。

## 18. 验收清单

- [ ] `PRD.md`、`SPEC.md`、`README.md` 存在。
- [ ] `data/kb_documents.json` 和 `data/eval_queries.json` 存在。
- [ ] `docker-compose.yml` 可启动 pgvector 16。
- [ ] `documents` 表导入 150 条记录。
- [ ] HNSW 与 GIN 索引存在。
- [ ] 导入与检索均为 LangGraph 工作流。
- [ ] 使用 SQLAlchemy 2.0 async + asyncpg ORM。
- [ ] Baseline 与 Enhanced 评测完成。
- [ ] `reports/results.md` 含真实数据、表格、图表与结论。
- [ ] `docs/roadmap.md` 覆盖扩展、缓存、时效性和 PII 治理。
- [ ] FastAPI `/api/v1/search` 可用。
- [ ] `pytest` 全部通过。
- [ ] `ruff check` 无错误。
- [ ] `run.ps1 all` 可执行。
- [ ] 未执行 `git push`。

## 19. 决策锁定

以下决策不可在实现中擅自变更：

1. 使用 LangGraph。
2. 导入与检索拆成两个 graph。
3. 使用 SQLAlchemy ORM，async 模式 + asyncpg。
4. Hybrid Search 是 dense + tsvector 两路。
5. 不使用 BGE-M3。
6. Embedding 使用 `bge-large-en-v1.5`。
7. Reranker 使用本地 `bge-reranker-v2-m3`。
8. 检索阶段不使用外部 API Key；DeepSeek 生成需要 `DEEPSEEK_API_KEY`，缺失时回退抽取式。
9. 不启用 LangGraph checkpointer。
10. 评测放在 graph 外。
11. 使用 `pytorch-gpu` conda 环境中的 CUDA torch。
12. 本机实际运行入口是 `run.ps1`。
13. 不执行 `git push`。
