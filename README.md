# 企业级向量检索与 RAG 坐席助手

本项目实现了面向信用卡客服坐席的向量检索与 RAG 引擎，包含 pgvector 索引构建、两路 Hybrid Search、RRF 融合、Cross-Encoder 重排序、定量评价和战略架构路线图。

## 1. 核心架构

```text
CLI / FastAPI
  -> LangGraph retrieval_graph
     -> embed_query
     -> child_dense_retrieve (chunk_children HNSW)
     -> child_sparse_retrieve (chunk_children GIN)
     -> child_rrf_fuse
     -> child_rerank (BGE-Reranker-v2-m3)
     -> parent_expand (还原原始 doc_id)
     -> DeepSeek generation
     -> build_answer
```

数据导入使用独立的 LangGraph `ingestion_graph`：

```text
load -> validate -> embed -> upsert -> build_parent_child -> create_index -> report
```

技术栈：

- Python 3.12.13
- LangGraph
- SQLAlchemy 2.0 async + asyncpg
- PostgreSQL 16 + pgvector
- FastAPI
- `BAAI/bge-large-en-v1.5`
- `BAAI/bge-reranker-v2-m3`
- uv + pyproject.toml + uv.lock

不使用 BGE-M3；检索不依赖外部 API Key。DeepSeek 生成需配置 `DEEPSEEK_API_KEY`，未配置或调用失败时回退抽取式回答。

## 2. 目录结构

```text
data/        标准化数据集
src/         导入、检索、评测、API、CLI 源码
docs/        战略架构路线图
reports/     评测报告与图表
tests/       单元与集成友好测试
PRD.md       产品需求文档
SPEC.md      技术规格文档
run.ps1      Windows 本机一键入口
Makefile     评分要求的 make target
```

## 3. 环境与模型

项目解释器：

```text
D:/ProgramFiles/anaconda3/envs/pytorch-gpu/python.exe
```

该环境已验证：

- torch 2.12.1+cu126
- CUDA available
- NVIDIA GeForce RTX 4050 Laptop GPU

模型路径：

```text
Embedding: D:/study/model/ai_models/embedding/BAAI/bge-large-en-v1.5
Reranker:  D:/study/model/ai_models/rerank/BAAI/bge-reranker-v2-m3
```

首次运行前可复制配置模板：

```powershell
Copy-Item .env.example .env
```

启用 DeepSeek 生成时，在 `.env` 中填写：

```text
DEEPSEEK_API_KEY=你的_key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

未填写 Key 或 API 调用失败时，系统自动回退抽取式回答。

## 4. 一键运行

本机没有 `make`，请使用 PowerShell：

```powershell
./run.ps1 setup
./run.ps1 db-up
./run.ps1 ingest
./run.ps1 eval
./run.ps1 eval-retrieval
```

`eval-retrieval` 仅运行检索评测，不调用 LLM API，生成 `reports/retrieval_results.md`。

完整流程：

```powershell
./run.ps1 all
```

启动 API：

```powershell
./run.ps1 api
```

API 地址：

```text
http://127.0.0.1:8000/docs
```

### Docker Compose 全栈启动

应用和数据库已支持通过 Docker Compose 一起启动：

```powershell
docker compose up -d --build
```

说明：

- `postgres` 服务使用 `pgvector/pgvector:pg16`。
- `app` 服务构建 FastAPI 应用并暴露 `8000` 端口。
- 本地模型目录会只读挂载到容器中：
  ```text
  D:/study/model/ai_models -> /models
  ```
- DeepSeek Key 从宿主机 `.env` 注入容器，不会写入镜像。
- 启动后可访问：
  ```text
  http://127.0.0.1:8000/docs
  ```

停止服务：

```powershell
docker compose down
```

## 5. API

健康检查：

```text
GET /healthz
```

搜索：

```text
POST /api/v1/search
```

请求示例：

```json
{
  "query": "What is the balance transfer fee for Everyday Freedom?",
  "top_k": 5
}
```

响应包含 `answer`、`evidence`、`generation_mode` 和分阶段 `latency_ms`，其中 `generation_mode` 为 `deepseek` 或 `extractive`。

## 6. 评测

两套评测口径，均不调用 LLM 生成（纯检索）：

```powershell
# 完整评测（含 LLM 生成、Judge），产出 results.md / metrics.json
D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe src\cli\main.py eval

# 纯检索评测（推荐，最快），产出 retrieval_results.md / retrieval_metrics.json + 图表
D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe src\cli\main.py eval-retrieval
```

评测输出：

```text
reports/results.md              完整评测报告
reports/metrics.json            完整指标
reports/retrieval_results.md    检索评测报告（含可视化）
reports/retrieval_metrics.json  检索指标
reports/figures/                5 张评估图
```

评测包含：

- Baseline：dense-only 向量检索
- Enhanced：dense + tsvector + RRF + rerank（父子上分块）
- HNSW `ef_search=40/80/120` 调参
- fixed_window / hierarchical 分块策略对比
- Baseline vs Enhanced（同 @K 预算，完整排序）
- 动态断崖截断（可选服务策略，@returned 口径）
- Recall@K / Precision@K / MRR / nDCG@K，以及动态截断下的 Recall/Precision/nDCG@returned
- P50-P95 延迟
- LLM-as-a-Judge（Context Relevance / Faithfulness）

调参细节见 `docs/tuning.md`。

## 7. 测试与检查

```powershell
& 'D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe' -m pytest
& 'D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe' -m ruff check src tests
```

## 8. 文档

- `PRD.md`：产品需求与范围
- `SPEC.md`：技术实现规格
- `docs/tuning.md`：调参链路（参数分层、方法论、实测结论、复现命令）
- `docs/roadmap.md`：生产扩展路线图
- `reports/results.md`：评测结果

## 9. 约束

- 报告数字必须来自实际运行。
- 评测标签以原始 `doc_id` 为准，分块命中后映射回来源文档。
- `.env` 含密钥，不提交；`.env.example` 提供模板。
