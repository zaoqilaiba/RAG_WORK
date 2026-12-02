# Evaluation Results

Benchmark queries: 30

## Setup

- Baseline: dense-only pgvector retrieval.
- Enhanced: dense + tsvector retrieval, RRF fusion, BGE reranking.
- Model: bge-large-en-v1.5 with bge-reranker-large.
- Answer generation: deepseek.
- Runtime `ef_search`: 40.
- Metrics are computed against the original `relevant_doc_ids`.

## Baseline vs Enhanced

### Retrieval quality

| System | Recall@5 | Precision@5 | NDCG@5 | Recall@10 | Precision@10 | NDCG@10 | MRR |
|---|---|---|---|---|---|---|---|
| Baseline | 0.9556 | 0.2600 | 0.9259 | 0.9889 | 0.1400 | 0.9412 | 0.9278 |
| Enhanced | 0.9889 | 0.2800 | 0.9710 | 1.0000 | 0.1433 | 0.9760 | 0.9833 |

### Latency

| System | Retrieval P50 (ms) | Retrieval P95 (ms) | End-to-end P50 (ms) | End-to-end P95 (ms) |
|---|---|---|---|---|
| Baseline | 9.3039 | 11.4373 | 9.3039 | 11.4373 |
| Enhanced | 84.5250 | 167.8506 | 16187.4850 | 18420.5253 |

### LLM-as-a-Judge (0-1, higher is better)

| System | Context Relevance | Faithfulness | Judged Cases |
|---|---|---|---|
| deepseek-chat | 0.9467 | 1.0000 | 30.0000 |

### HNSW ef_search tuning (dense baseline)

| System | Recall@10 | NDCG@10 | Retrieval P50 (ms) | Retrieval P95 (ms) |
|---|---|---|---|---|
| ef_search=40 | 0.9889 | 0.9412 | 10.0740 | 18.9370 |
| ef_search=80 | 0.9889 | 0.9412 | 10.4013 | 13.1071 |
| ef_search=120 | 0.9889 | 0.9412 | 10.4252 | 13.3106 |

### Chunking strategy comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| original | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 10.3215 | 19.8077 |
| fixed_window | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 8.0944 | 12.4512 |
| hierarchical | 0.9889 | 0.1400 | 0.9778 | 0.9683 | 8.8261 | 15.4467 |

### Parent-child chunking comparison

| System | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 (ms) | P95 (ms) |
|---|---|---|---|---|---|---|
| parent_child_dense | 1.0000 | 0.1433 | 0.9278 | 0.9425 | 22.9727 | 29.3057 |
| parent_child_hybrid_rerank_full | 1.0000 | 0.1433 | 0.8972 | 0.9181 | 53.9935 | 79.2988 |
| parent_child_hybrid_rerank_summary | 1.0000 | 0.1433 | 0.8761 | 0.9054 | 53.9935 | 79.2988 |

## Visualization

![Baseline vs Enhanced](figures/baseline_vs_enhanced.png)

## Conclusion

Enhanced changes Recall@10 by +0.0111 and NDCG@10 by +0.0348 compared with the dense-only baseline. Latency is reported for both index retrieval and the complete pipeline; the sub-100ms target applies to index retrieval, while reranking is reported separately.

The chunking experiment maps every chunk back to its source `doc_id` set so that all systems are evaluated against the same gold labels.
