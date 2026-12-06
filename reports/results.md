# Evaluation Results

Benchmark queries: 30

## Setup

- Baseline: dense-only pgvector retrieval.
- Enhanced: dense + tsvector retrieval, RRF fusion, BGE reranking.
- Model: bge-large-en-v1.5 with bge-reranker-v2-m3.
- Answer generation: deepseek.
- Runtime `ef_search`: 40.
- Metrics are computed against the original `relevant_doc_ids`.

## Baseline vs Enhanced

### Retrieval quality

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9889 | 0.2800 | 0.9714 | 1.0000 | 0.1433 | 0.9770 | 0.9833 |

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) | End-to-end P50 (ms) | End-to-end P95 (ms) |
|---|---|---|---|---|
| Baseline | 10.8421 | 14.3449 | 10.8421 | 14.3449 |
| Enhanced | 76.3820 | 147.5597 | 1946.3710 | 2598.3721 |

### LLM-as-a-Judge (0-1, higher is better)

| System | Context Relevance | Faithfulness | Judged Cases |
|---|---|---|---|
| deepseek-chat | 0.9867 | 1.0000 | 30.0000 |

### HNSW ef_search tuning (dense baseline)

| System | Recall@10 | NDCG@10 | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|---|---|
| ef_search=40 | 0.9889 | 0.9412 | 8.5104 | 12.8356 |
| ef_search=80 | 0.9889 | 0.9412 | 10.0344 | 35.7592 |
| ef_search=120 | 0.9889 | 0.9412 | 8.8623 | 16.2072 |

### Chunking strategy comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 8.4899 | 12.6128 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 8.4597 | 14.4473 |
| hierarchical | 0.9889 | 0.1400 | 0.9778 | 0.9683 | 8.2404 | 9.2888 |

### Parent-child chunking comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| parent_child_dense | 1.0000 | 0.1433 | 0.9278 | 0.9425 | 20.1119 | 37.6411 |
| parent_child_hybrid_rerank_full | 1.0000 | 0.1433 | 0.8972 | 0.9181 | 45.8278 | 67.8147 |
| parent_child_hybrid_rerank_summary | 1.0000 | 0.1433 | 0.8972 | 0.9181 | 45.8278 | 67.8147 |

## Visualization

![Baseline vs Enhanced](figures/baseline_vs_enhanced.png)

## Conclusion

Enhanced changes Recall@10 by +0.0111 and NDCG@10 by +0.0358 compared with the dense-only baseline. Latency is reported for both index retrieval and the complete pipeline; the sub-100ms target applies to index retrieval, while reranking is reported separately.

The chunking experiment maps every chunk back to its source `doc_id` set so that all systems are evaluated against the same gold labels.
