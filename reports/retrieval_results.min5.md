# Retrieval-only Evaluation Results

## Setup

- Query count: 30
- Mode: retrieval-only
- Embedding: bge-large-en-v1.5
- Reranker: bge-reranker-v2-m3
- Reranker normalize: True
- Dense/Sparse/Fused: 50/50/15
- Dynamic top-k: min=5, max=10, gap_ratio=0.35, gap_abs=0.2

## Retrieval Quality

### Core Metrics

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9889 | 0.2800 | 0.9714 | 1.0000 | 0.1433 | 0.9770 | 0.9833 |

### Fair Metrics (K = actual returned count)

| System | Precision@returned | Recall@returned | Avg Returned | NDCG@5 | Recall@5 |
|---|---|---|---|---|---|
| Baseline | 0.1400 | 0.9889 | 10.0000 | 0.9259 | 0.9556 |
| Enhanced | 0.2262 | 1.0000 | 7.4000 | 0.9714 | 0.9889 |

> **口径说明**：Enhanced 采用动态重排截断，平均仅返回 7.40 条（Baseline 固定返回 10 条）。固定 `Precision@10`/`Recall@10` 以 10 为分母，会不公平地惩罚"少而准"的系统。`Precision@returned` 与 `Recall@returned` 以实际返回条数为分母，是更公平的对比口径。

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|
| Baseline | 11.6399 | 17.7554 |
| Enhanced | 77.1070 | 108.6298 |


## Dynamic Rerank Top-k

- Average kept top-k: 7.4
- Cliff triggered queries: 19

| Query ID | Kept top-k | Triggered | Cut rank | Gap abs | Gap ratio |
|---|---:|---|---:|---:|---:|
| Q-001 | 5 | true | 5 | 0.285086 | 0.295716 |
| Q-002 | 10 | false | 0 | 0.0 | 0.0 |
| Q-003 | 6 | true | 6 | 0.142698 | 0.481685 |
| Q-004 | 9 | true | 9 | 0.083342 | 0.373383 |
| Q-005 | 6 | true | 6 | 0.00781 | 0.630657 |
| Q-006 | 5 | true | 5 | 0.265982 | 0.97883 |
| Q-007 | 10 | false | 0 | 0.0 | 0.0 |
| Q-008 | 5 | true | 5 | 0.260627 | 0.442131 |
| Q-009 | 5 | true | 5 | 0.010422 | 0.726943 |
| Q-010 | 7 | true | 7 | 0.003001 | 0.458911 |
| Q-011 | 5 | true | 5 | 0.010322 | 0.475733 |
| Q-012 | 10 | false | 0 | 0.0 | 0.0 |
| Q-013 | 5 | true | 5 | 0.073832 | 0.472575 |
| Q-014 | 5 | true | 5 | 0.006639 | 0.691771 |
| Q-015 | 10 | false | 0 | 0.0 | 0.0 |
| Q-016 | 7 | true | 7 | 0.186456 | 0.476728 |
| Q-017 | 10 | false | 0 | 0.0 | 0.0 |
| Q-018 | 10 | false | 0 | 0.0 | 0.0 |
| Q-019 | 6 | true | 6 | 0.122323 | 0.594913 |
| Q-020 | 7 | true | 7 | 0.106134 | 0.402345 |
| Q-021 | 10 | false | 0 | 0.0 | 0.0 |
| Q-022 | 5 | true | 5 | 0.597305 | 0.773009 |
| Q-023 | 5 | true | 5 | 0.0247 | 0.416397 |
| Q-024 | 10 | false | 0 | 0.0 | 0.0 |
| Q-025 | 6 | true | 6 | 0.000513 | 0.630491 |
| Q-026 | 5 | true | 5 | 0.015443 | 0.654386 |
| Q-027 | 8 | true | 8 | 0.135963 | 0.371116 |
| Q-028 | 10 | false | 0 | 0.0 | 0.0 |
| Q-029 | 10 | false | 0 | 0.0 | 0.0 |
| Q-030 | 10 | false | 0 | 0.0 | 0.0 |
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

