# EDGAR-Sentinel Retrieval Ablation Report

- **Embedding backend:** `fastembed`
- **Reranker backend:** `fastembed`
- **Refusal threshold:** `0.28`
- **Sealed eval set:** 12 answerable + 6 unanswerable traps

| Stage | Recall@1 | Recall@5 | MRR | Trap Refusal | False Refusal | p50 (ms) | p95 (ms) | Est. $/1K req |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive_dense` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 9.07 | 10.11 | $0.04 |
| `hierarchical_dense` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 9.02 | 10.13 | $0.04 |
| `hybrid_rrf` | 91.7% | 100.0% | 0.958 | 0.0% | 0.0% | 8.62 | 10.45 | $0.04 |
| `hybrid_rerank_refusal` | 100.0% | 100.0% | 1.000 | 100.0% | 0.0% | 202.23 | 208.48 | $0.04 |

## Honest Failure Diagnostics

- Zero regressions on sealed set.
