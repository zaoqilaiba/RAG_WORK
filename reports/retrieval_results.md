# Retrieval-only Evaluation Results

## Setup

- Query count: 30
- Mode: retrieval-only
- Embedding: bge-large-en-v1.5
- Reranker: bge-reranker-v2-m3
- Reranker normalize: True
- Dense/Sparse/Fused: 50/50/15
- Dynamic top-k: min=1, max=10, gap_ratio=0.2, gap_abs=0.05

## Retrieval Quality

### Core Metrics

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9889 | 0.2800 | 0.9714 | 1.0000 | 0.1433 | 0.9770 | 0.9833 |

> **评测口径**：Core Metrics 中 Enhanced 使用**完整重排排序（不截断）**，与 Baseline 在相同 @K 预算下直接可比，这是检索能力的公平对比。

### Serving Policy (both apply same dynamic cliff truncation)

| System | Precision@returned | Recall@returned | Avg Returned | NDCG@5 | NDCG@10 | MRR | Recall@10 |
|---|---|---|---|---|---|---|---|
| Baseline (serving) | 0.6867 | 0.9333 | 4.1000 | 0.8965 | 0.9066 | 0.9278 | 0.9333 |
| Enhanced (serving) | 0.8717 | 0.9111 | 1.6333 | 0.9183 | 0.9183 | 0.9833 | 0.9111 |

> **服务策略说明**：上线时 Baseline 与 Enhanced **都套用同一动态断崖截断**，平均返回 Baseline 4.10 条 / Enhanced 1.63 条。`Precision@returned`/`Recall@returned` 以实际返回条数为分母，这是"上线用谁"的同口径对等比较。

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|
| Baseline | 8.2741 | 33.8936 |
| Enhanced | 62.5055 | 101.6959 |


## Dynamic Rerank Top-k

- Average kept top-k: 1.6333
- Cliff triggered queries: 30

| Query ID | Kept top-k | Triggered | Cut rank | Gap abs | Gap ratio |
|---|---:|---|---:|---:|---:|
| Q-001 | 5 | true | 5 | 0.285086 | 0.295716 |
| Q-002 | 4 | true | 4 | 0.119236 | 0.128521 |
| Q-003 | 1 | true | 1 | 0.182573 | 0.18276 |
| Q-004 | 3 | true | 3 | 0.091259 | 0.096478 |
| Q-005 | 2 | true | 2 | 0.602452 | 0.639059 |
| Q-006 | 2 | true | 2 | 0.146331 | 0.172034 |
| Q-007 | 1 | true | 1 | 0.969867 | 0.971725 |
| Q-008 | 1 | true | 1 | 0.052811 | 0.053021 |
| Q-009 | 1 | true | 1 | 0.077463 | 0.541443 |
| Q-010 | 1 | true | 1 | 0.16945 | 0.172189 |
| Q-011 | 4 | true | 4 | 0.937149 | 0.977371 |
| Q-012 | 1 | true | 1 | 0.159186 | 0.16074 |
| Q-013 | 1 | true | 1 | 0.05014 | 0.050245 |
| Q-014 | 1 | true | 1 | 0.113036 | 0.12137 |
| Q-015 | 1 | true | 1 | 0.969039 | 0.997905 |
| Q-016 | 1 | true | 1 | 0.052814 | 0.052898 |
| Q-017 | 1 | true | 1 | 0.109916 | 0.110062 |
| Q-018 | 1 | true | 1 | 0.47578 | 0.479848 |
| Q-019 | 1 | true | 1 | 0.134561 | 0.134946 |
| Q-020 | 3 | true | 3 | 0.19099 | 0.203563 |
| Q-021 | 1 | true | 1 | 0.086822 | 0.086859 |
| Q-022 | 1 | true | 1 | 0.089839 | 0.089906 |
| Q-023 | 1 | true | 1 | 0.401264 | 0.403523 |
| Q-024 | 1 | true | 1 | 0.941416 | 0.942344 |
| Q-025 | 1 | true | 1 | 0.788143 | 0.790029 |
| Q-026 | 1 | true | 1 | 0.700419 | 0.713098 |
| Q-027 | 1 | true | 1 | 0.250347 | 0.251323 |
| Q-028 | 1 | true | 1 | 0.437557 | 0.439167 |
| Q-029 | 1 | true | 1 | 0.847689 | 0.850263 |
| Q-030 | 4 | true | 4 | 0.075006 | 0.081915 |
### HNSW ef_search Tuning

| System | Recall@10 | NDCG@10 |
|---|---|---|
| ef_search=40 | 0.9889 | 0.9412 |
| ef_search=80 | 0.9889 | 0.9412 |
| ef_search=120 | 0.9889 | 0.9412 |

### Chunking Strategy Comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 |
|---|---|---|---|---|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 |
| hierarchical | 0.9889 | 0.1400 | 0.9778 | 0.9683 |

### Parent-child Chunking Comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 |
|---|---|---|---|---|
| parent_child_dense | 1.0000 | 0.1433 | 0.9278 | 0.9425 |
| parent_child_hybrid_rerank_full | 1.0000 | 0.1433 | 0.8972 | 0.9181 |
| parent_child_hybrid_rerank_summary | 1.0000 | 0.1433 | 0.8972 | 0.9181 |


## Visualization

![Retrieval Quality](figures/baseline_vs_enhanced.png)

![Serving Policy](figures/serving_policy.png)

![HNSW ef_search Tuning](figures/hnsw_ef_search_tuning.png)

![Chunking Strategy Comparison](figures/chunking_comparison.png)

![Latency](figures/latency_comparison.png)

