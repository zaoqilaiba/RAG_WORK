# Evaluation Results

Benchmark queries: 30

## Setup

- Baseline: dense-only pgvector retrieval.
- Enhanced: dense + tsvector retrieval, RRF fusion, BGE reranking.
- Model: bge-large-en-v1.5 with bge-reranker-v2-m3.
- Answer generation: extractive.
- Runtime `ef_search`: 40.
- Metrics are computed against the original `relevant_doc_ids`.

## Baseline vs Enhanced

### Retrieval quality

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 1.0000 | 0.2867 | 0.9771 | 1.0000 | 0.1433 | 0.9771 | 0.9833 |

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) | End-to-end P50 (ms) | End-to-end P95 (ms) |
|---|---|---|---|---|
| Baseline | 7.7993 | 8.6077 | 7.7993 | 8.6077 |
| Enhanced | 62.5235 | 91.1556 | 605.3745 | 683.6090 |

### HNSW ef_search tuning (dense baseline)

| System | Recall@10 | NDCG@10 | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|---|---|
| ef_search=40 | 0.9889 | 0.9412 | 7.8525 | 9.4216 |
| ef_search=80 | 0.9889 | 0.9412 | 7.9721 | 9.1682 |
| ef_search=120 | 0.9889 | 0.9412 | 7.7534 | 11.2147 |

### Chunking strategy comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 7.9746 | 13.0870 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 7.5625 | 8.0691 |
| hierarchical | 0.9889 | 0.1400 | 0.9778 | 0.9683 | 7.6175 | 8.3508 |

### Parent-child chunking comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| parent_child_dense | 1.0000 | 0.1433 | 0.9278 | 0.9425 | 18.1058 | 21.6314 |
| parent_child_hybrid_rerank_full | 1.0000 | 0.1433 | 0.8972 | 0.9181 | 40.1287 | 44.2213 |
| parent_child_hybrid_rerank_summary | 1.0000 | 0.1433 | 0.8928 | 0.9143 | 40.1287 | 44.2213 |

## Visualization

![Baseline vs Enhanced](figures/baseline_vs_enhanced.png)

## Conclusion

Enhanced changes Recall@10 by +0.0111 and NDCG@10 by +0.0359 compared with the dense-only baseline. Latency is reported for both index retrieval and the complete pipeline; the sub-100ms target applies to index retrieval, while reranking is reported separately.

The chunking experiment maps every chunk back to its source `doc_id` set so that all systems are evaluated against the same gold labels.
