# Retrieval-only Evaluation Results

## Setup

- Query count: 30
- Mode: retrieval-only
- Embedding: bge-large-en-v1.5
- Reranker: bge-reranker-v2-m3
- Reranker normalize: True
- Dense/Sparse/Fused: 50/50/15
- Dynamic top-k: min=3, max=10, gap_ratio=0.2, gap_abs=0.2

## Retrieval Quality

### Core Metrics

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9556 | 0.2600 | 0.9526 | 0.9556 | 0.1300 | 0.9526 | 0.9833 |

### Fair Metrics (K = actual returned count)

| System | Precision@returned | Recall@returned | Avg Returned | NDCG@5 | Recall@5 |
|---|---|---|---|---|---|
| Baseline | 0.1400 | 0.9889 | 10.0000 | 0.9259 | 0.9556 |
| Enhanced | 0.3557 | 0.9556 | 4.2000 | 0.9526 | 0.9556 |

> **口径说明**：Enhanced 采用动态重排截断，平均仅返回 4.20 条（Baseline 固定返回 10 条）。固定 `Precision@10`/`Recall@10` 以 10 为分母，会不公平地惩罚"少而准"的系统。`Precision@returned` 与 `Recall@returned` 以实际返回条数为分母，是更公平的对比口径。

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|
| Baseline | 10.0757 | 13.9600 |
| Enhanced | 59.9835 | 118.2677 |


## Dynamic Rerank Top-k

- Average kept top-k: 4.2
- Cliff triggered queries: 28

| Query ID | Kept top-k | Triggered | Cut rank | Gap abs | Gap ratio |
|---|---:|---|---:|---:|---:|
| Q-001 | 5 | true | 5 | 0.285086 | 0.295716 |
| Q-002 | 10 | false | 0 | 0.0 | 0.0 |
| Q-003 | 4 | true | 4 | 0.254302 | 0.404457 |
| Q-004 | 4 | true | 4 | 0.572545 | 0.669924 |
| Q-005 | 3 | true | 3 | 0.303909 | 0.893152 |
| Q-006 | 3 | true | 3 | 0.315296 | 0.447697 |
| Q-007 | 5 | true | 5 | 0.004287 | 0.393215 |
| Q-008 | 3 | true | 3 | 0.231118 | 0.26765 |
| Q-009 | 4 | true | 4 | 0.021544 | 0.600425 |
| Q-010 | 3 | true | 3 | 0.004533 | 0.409435 |
| Q-011 | 4 | true | 4 | 0.937149 | 0.977371 |
| Q-012 | 3 | true | 3 | 0.714131 | 0.932781 |
| Q-013 | 3 | true | 3 | 0.530269 | 0.768349 |
| Q-014 | 3 | true | 3 | 0.05189 | 0.362998 |
| Q-015 | 4 | true | 4 | 0.001044 | 0.781811 |
| Q-016 | 4 | true | 4 | 0.422507 | 0.459138 |
| Q-017 | 3 | true | 3 | 0.177389 | 0.231173 |
| Q-018 | 3 | true | 3 | 0.011952 | 0.240131 |
| Q-019 | 3 | true | 3 | 0.436938 | 0.511689 |
| Q-020 | 3 | true | 3 | 0.19099 | 0.203563 |
| Q-021 | 10 | false | 0 | 0.0 | 0.0 |
| Q-022 | 5 | true | 5 | 0.597305 | 0.773009 |
| Q-023 | 3 | true | 3 | 0.085601 | 0.5889 |
| Q-024 | 3 | true | 3 | 0.024822 | 0.485021 |
| Q-025 | 3 | true | 3 | 0.000726 | 0.381057 |
| Q-026 | 3 | true | 3 | 0.029356 | 0.23036 |
| Q-027 | 7 | true | 7 | 0.096049 | 0.207714 |
| Q-028 | 3 | true | 3 | 0.112573 | 0.298355 |
| Q-029 | 3 | true | 3 | 0.04993 | 0.448841 |
| Q-030 | 9 | true | 9 | 0.185052 | 0.288553 |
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

