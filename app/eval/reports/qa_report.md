# Q&A Evaluation Report

- **Questions evaluated:** 85
- **Overall accuracy:** 89.4%
- **Citation validity:** 100.0%
- **False abstention rate (answerable):** 1.6%
- **Retrieval (P@k / R@k / MRR):** 0.258 / 0.968 / 0.890

## Accuracy by Category

| Category | Correct | Total | Accuracy |
|---|---:|---:|---:|
| access_control | 9 | 9 | 100.0% |
| eligibility | 11 | 11 | 100.0% |
| knowledge | 22 | 31 | 71.0% |
| record | 15 | 15 | 100.0% |
| skill_gap | 6 | 6 | 100.0% |
| unanswerable | 13 | 13 | 100.0% |

## Retrieval Ablations (Knowledge Questions)

| Mode | Recall@k | MRR |
|---|---:|---:|
| hybrid | 0.968 | 0.890 |
| bm25_only | 0.968 | 0.919 |
| vector_only | 0.903 | 0.825 |
