# Evaluation Results

Benchmark queries: 30

## Setup

- Baseline: dense-only pgvector retrieval.
- Enhanced: dense + tsvector retrieval, RRF fusion, BGE reranking.
- Model: BAAI/bge-large-en-v1.5 with BAAI/bge-reranker-large.
- Answer generation: deepseek.
- Runtime `ef_search`: 40.
- Metrics are computed against the original `relevant_doc_ids`.

## Baseline vs Enhanced

### Retrieval quality

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9889 | 0.2800 | 0.9710 | 1.0000 | 0.1433 | 0.9766 | 0.9833 |

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) | End-to-end P50 (ms) | End-to-end P95 (ms) |
|---|---|---|---|---|
| Baseline | 9.7687 | 11.7909 | 9.7687 | 11.7909 |
| Enhanced | 40.7275 | 87.1687 | 1104.0660 | 1617.4800 |

### HNSW ef_search tuning (dense baseline)

| System | Recall@10 | NDCG@10 | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|---|---|
| ef_search=40 | 0.9889 | 0.9412 | 9.6536 | 14.6234 |
| ef_search=80 | 0.9889 | 0.9412 | 9.0118 | 10.2333 |
| ef_search=120 | 0.9889 | 0.9412 | 8.6877 | 13.6348 |

### Chunking strategy comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 9.3910 | 15.0900 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 8.5651 | 14.5794 |
| hierarchical | 0.9889 | 0.1400 | 0.9778 | 0.9683 | 8.2355 | 8.8949 |

### Parent-child chunking comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| parent_child_dense | 1.0000 | 0.1433 | 0.9278 | 0.9425 | 20.7806 | 55.2893 |
| parent_child_hybrid_rerank_full | 1.0000 | 0.1433 | 0.8972 | 0.9181 | 36.3085 | 80.2616 |
| parent_child_hybrid_rerank_summary | 1.0000 | 0.1433 | 0.8928 | 0.9143 | 36.3085 | 80.2616 |

## Visualization

![Baseline vs Enhanced](figures/baseline_vs_enhanced.png)

## Conclusion

Enhanced changes Recall@10 by +0.0111 and NDCG@10 by +0.0354 compared with the dense-only baseline. Latency is reported for both index retrieval and the complete pipeline; the sub-100ms target applies to index retrieval, while reranking is reported separately.

The chunking experiment maps every chunk back to its source `doc_id` set so that all systems are evaluated against the same gold labels.
