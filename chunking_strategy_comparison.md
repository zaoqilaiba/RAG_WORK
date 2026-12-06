# 切块策略对比

| 方案 | 切法 | Recall@10 | Precision@10 | MRR | NDCG@10 | P50 | P95 |
|:-:|---|---:|---:|---:|---:|---:|---:|
| original | 整篇文档一个 chunk | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 10.32ms | 19.81ms |
| fixed_window | 固定窗口 160 tokens，overlap 40 | 0.9667 | 0.1333 | 0.9278 | 0.9319 | 8.09ms | 12.45ms |
| parent_child_dense | child 检索后parent生成 | 1.0000 | 0.1433 | 0.9278 | 0.9425 | 22.97ms | 29.31ms |
