# 调参链路（Tuning Pipeline）

本文档完整描述本项目的调参链路：从**参数分层 → 可调项清单 → 调参方法论 → 实测结论 → 复现命令**。
所有数字均来自实际运行（`reports/retrieval_metrics.json`、`reports/sweep_*.json`）。

---

## 1. 调参链路总览

调参不是孤立地改一个数，而是沿检索链路**逐层收紧**。每一层都有明确的旋钮、目标和测量口径：

```
              ┌─────────────────────────────────────────────────────────────┐
              │  Layer 1  存储/索引层：HNSW 建索引参数 m / ef_construction      │
              │  Layer 2  召回层：dense_top_k / sparse_top_k / ef_search        │
              │  Layer 3  融合层：rrf_k / fused_top_k                            │
              │  Layer 4  重排 + 返回层：rerank / final_top_k / 动态断崖阈值      │
              │  Layer 5  分块策略层：original / fixed_window / hierarchical     │
              └─────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                    评测（eval-retrieval，无 LLM 生成，纯检索）
                    → reports/retrieval_metrics.json + reports/figures/*.png
```

> 核心原则：**每一层只调该层的旋钮，其余固定；用同一套 30 条评测 query 和同一 gold label 衡量；改动前后必须能复现对比。**

---

## 2. 参数分层与可调项

### Layer 1：HNSW 索引参数（建索引时生效）

| 参数 | 键 | 默认值 | 作用 |
|------|----|--------|------|
| 每点邻居数 | `HNSW_M` | 16 | 图密度；越大召回越高，内存/建索引越慢 |
| 建图候选池 | `HNSW_EF_CONSTRUCTION` | 64 | 建图时搜索宽度；越大图质量越高，建索引越慢 |

> 代码：`src/db/repository.py`（`CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WITH (m=, ef_construction=)`）。
> 当前 150 条数据用 pgvector 默认值 `m=16 / ef_construction=64` 已足够；数据量放大后需重调（见 roadmap）。

### Layer 2：召回层

| 参数 | 键 | 默认值 | 作用 |
|------|----|--------|------|
| 稠密召回数 | `DENSE_TOP_K` | 50 | 向量检索取多少候选 |
| 稀疏召回数 | `SPARSE_TOP_K` | 50 | 全文检索取多少候选 |
| 查询搜索宽度 | `EF_SEARCH_VALUES` | `[40,80,120]` | HNSW 查询时 `ef_search`，逐个评测 |
| 运行值 | 代码默认 | 40 | 选定质量一致时的最小工作量 |

> 代码：`src/retrieval/nodes.py`（`child_dense_retrieve` / `child_sparse_retrieve`），`repository.set_ef_search`。

### Layer 3：融合层

| 参数 | 键 | 默认值 | 作用 |
|------|----|--------|------|
| RRF 平滑常数 | `RRF_K` | 60 | `score = 1/(k+rank)`，k 越大排名差距越平缓 |
| 融合保留数 | `FUSED_TOP_K` | 15 | 两路融合后进入重排的候选数（曾为 30，调为 15） |

> 代码：`src/retrieval/fusion.py`（`reciprocal_rank_fusion`），`src/retrieval/nodes.py`（`child_rrf_fuse`）。
> 约束：`dense/sparse/fused_top_k ≥ final_top_k`，`fused_top_k ≥ rerank_max_topk`（`config.py` 校验）。

### Layer 4：重排 + 返回层（最核心的调参区）

| 参数 | 键 | 默认值 | 作用 |
|------|----|--------|------|
| 重排器归一化 | `RERANKER_NORMALIZE` | true | 将分数 Sigmoid 归一到 [0,1]，动态断崖才能比较 |
| 返回上限 | `RERANK_MAX_TOPK` | 10 | 动态断崖最多返回几条 |
| 返回下限 | `RERANK_MIN_TOPK` | 1 | 动态断崖最少返回几条（`min=1` 即"完全由打分决定"） |
| 相对断崖阈值 | `RERANK_GAP_RATIO` | 0.2 | 相邻分数相对跌幅 ≥ 此值则在此截断 |
| 绝对断崖阈值 | `RERANK_GAP_ABS` | 0.05 | 相邻分数绝对差 ≥ 此值则在此截断 |
| 最终展示数 | `FINAL_TOP_K` | 10 | 父级展开后展示的证据上限 |

> 代码：`src/retrieval/nodes.py`（`_dynamic_rerank_topk`、`child_rerank`）。
> 动态断崖逻辑：在 `[min, max)` 内扫描相邻分数，命中 `gap_abs` 或 `gap_ratio` 任一阈值即截断。

### Layer 5：分块策略层（离线对比，非在线旋钮）

| 策略 | 说明 |
|------|------|
| `original` | 整文档作为一个块 |
| `fixed_window` | 固定滑窗（160 词 / 40 重叠） |
| `hierarchical` | 按 policy_code + 分类聚合的层级块 |
| parent-child | 在线主链路：child 检索、parent 还原（见下节结论） |

> 代码：`src/eval/chunking.py`（`build_chunk_variants` / `build_parent_child_chunks`）。

---

## 3. 调参方法论

### 3.1 统一评测基线

调参的一切比较都基于 `eval-retrieval`（纯检索，**不调用 LLM 生成**），固定：

- 30 条评测 query（`data/eval_queries.json`）与 gold `relevant_doc_ids`
- 指标：Recall@K / Precision@K / NDCG@K / MRR / P50-P95 延迟
- 同口径对比：评测时 Enhanced 用**完整排序（不截断）**评 @K，与 baseline 同预算（见 `run_enhanced_retrieval_only(truncate=False)`）。

### 3.2 离线回放扫描（关键手法）

重排打分是最贵的一步。调 `rerank` 相关参数时，**每个 query 只跑一次 reranker，缓存分数**，再对上百组 `(min_topk, gap_ratio, gap_abs)` 离线回放，几分钟扫完整网格：

> 代码：`scripts/sweep_rerank.py`（复用单次打分 + 遍历截断配置 + 帕累托前沿排序）。

### 3.3 先定目标，再选点

精确率与召回是**跷跷板**（返回越少精确率越高、召回越低）。调参不是找"最大值"，而是在约束下选点：

- **召回优先**：`min` 要大（如 5），保证不漏
- **精确率优先**：`min` 小（如 1），让打分决定，少而准
- **当前采用**：`min=1 / ratio=0.2 / abs=0.05`（断崖版，平均返回 1.63 条）

---

## 4. 实测结论

### 4.1 索引层：ef_search 调参（dense baseline）

| ef_search | Recall@10 | NDCG@10 | P50 (ms) | P95 (ms) |
|-----------|-----------|---------|----------|----------|
| 40 | 0.9889 | 0.9412 | 9.77 | 12.00 |
| 80 | 0.9889 | 0.9412 | 8.95 | 28.33 |
| 120 | 0.9889 | 0.9412 | 8.49 | 17.05 |

> **结论**：在当前 150 条数据上 `ef_search` 对质量无影响，选择 **40**（最小搜索工作量，P95 仍达标）。

### 4.2 分块策略对比

| 策略 | Recall@10 | Precision@10 | MRR | NDCG@10 |
|------|-----------|--------------|-----|---------|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 |
| **hierarchical** | **0.9889** | **0.1400** | **0.9778** | **0.9683** |

> **结论**：层级分块（hierarchical）在全指标上最优 → 在线主链路采用 **parent-child**（child 检索 + parent 还原），兼顾精度与上下文完整性。

### 4.3 融合层：fused_top_k 30 → 15

- 融合候选从 30 缩小到 15 后，重排输入更聚焦、延迟下降，Recall/NDCG 不降反升（NDCG@10 0.9526 → 0.9770）→ **定 15**。

### 4.4 重排 + 返回层：动态断崖调参（核心）

在 `min=1` 约束下对 `ratio × abs` 做细网格扫描（150+ 组），帕累托前沿示意：

| ratio | abs | Recall@10 | Precision@returned | 平均返回 |
|-------|-----|-----------|--------------------|----------|
| 0.58 | 0.15 | 0.9444 | 0.6720 | 2.97 |
| 0.58 | 0.10 | 0.9333 | 0.7326 | 2.57 |
| ~0.2 | 0.05 | **0.9111** | **0.8717** | **1.63** ← 采用 |
| ~0.2 | 0.02 | 0.8611 | 0.9833 | 1.07 |

> **结论**：`min=1` 下召回上限为 0.944（确定性），调参只能在 PR 曲线上选点。
> **当前采用 `min=1 / ratio=0.2 / abs=0.05`**：平均返回 1.63 条、Precision@returned 0.87，是"少而准"策略的平衡点。

### 4.5 基线 vs 改进（同 @K，完整排序）

| 指标 | Baseline | Enhanced | 提升 |
|------|----------|----------|------|
| Recall@10 | 0.9889 | 1.0000 | +0.0111 |
| NDCG@10 | 0.9412 | 0.9770 | +0.0358 |
| MRR | 0.9278 | 0.9833 | +0.0555 |
| Recall@5 | 0.9556 | 0.9889 | +0.0333 |
| NDCG@5 | 0.9259 | 0.9714 | +0.0455 |

---

## 5. 当前生效参数速查（`.env`）

```ini
# Layer 1 索引
HNSW_M=16
HNSW_EF_CONSTRUCTION=64
EF_SEARCH_VALUES=[40,80,120]

# Layer 2 召回
DENSE_TOP_K=50
SPARSE_TOP_K=50

# Layer 3 融合
RRF_K=60
FUSED_TOP_K=15

# Layer 4 重排 + 返回（动态断崖）
RERANKER_NORMALIZE=true
RERANK_MAX_TOPK=10
RERANK_MIN_TOPK=1
RERANK_GAP_RATIO=0.2
RERANK_GAP_ABS=0.05
FINAL_TOP_K=10

# 模型推理
USE_FP16=true
EMBEDDING_BATCH_SIZE=16
RERANK_BATCH_SIZE=16
MAX_SEQ_LENGTH=512
```

---

## 6. 复现命令

```powershell
cd D:\ProgramData\uv\rag_work

# 1) 跑纯检索评测（不调 LLM），自动生成报告 + 图表
D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe src\cli\main.py eval-retrieval

# 2) 仅重生成图表（复用已有 metrics）
D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe scripts\make_figures.py

# 3) 离线回放扫描断崖参数（复用单次 reranker 打分）
D:\ProgramFiles\anaconda3\envs\pytorch-gpu\python.exe scripts\sweep_rerank.py
```

产物：

- `reports/retrieval_metrics.json` — 全量指标
- `reports/retrieval_results.md` — 对比报告（含图表引用）
- `reports/figures/*.png` — 5 张评估图
- `reports/sweep_*.json` — 断崖参数扫描全量结果

---

## 7. 调参避坑清单

1. **改 `.env` 不生效？** `Settings` 优先读环境变量/`.env`，改 `config.py` 默认值必须同步改 `.env`（三处：`config.py` / `.env` / `.env.example`）。
2. **评测口径别混**：服务态（截断）和检索能力（不截断）要分开评，否则 @K 在不同返回条数下不可比。
3. **算子类要匹配**：索引 `vector_cosine_ops` 必须对应查询的 `cosine_distance`，否则索引失效退化为全表扫描。
4. **索引参数只影响建索引**：`m`/`ef_construction` 改完要**重建索引**才生效；查询宽度是 `ef_search`。
5. **断崖需归一化**：`RERANKER_NORMALIZE=true` 才能让相对/绝对阈值有稳定意义。
6. **小数据天花板**：本数据集每 query 仅 1~3 个相关文档，Recall/Precision 的天花板由数据决定，调参不能突破。
