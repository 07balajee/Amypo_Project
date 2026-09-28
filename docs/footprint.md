# Model footprint (M2)

Measured 2026-09-28T04:47:54+00:00 by `scripts/measure_footprint.py` (CPU only; Docker VM memory 7582 MB). Regenerate after changing models, context sizes or thread counts.

## RAM (docker stats, MB)

| Container | Idle | Peak |
|---|---:|---:|
| inference | 862 | 1104 |
| remote-tier | 2803 | 2803 |
| embedding | 498 | 714 |
| reranker | 576 | 660 |
| **model servers total** | **4739** | **5281** |

Model servers peak at 5281 MB: within the 7168 MB target / 8192 MB budget (router, qa, dashboard and MySQL are extra).

## Chat tiers

| Tier | Prompt | Prompt tok | Gen tok | Prompt tok/s | Gen tok/s | Wall ms |
|---|---|---:|---:|---:|---:|---:|
| inference | short | 43 | 119 | 30.4 | 31.2 | 3705 |
| inference | long | 1234 | 25 | 77.4 | 26.5 | 5518 |
| remote-tier | short | 49 | 83 | 16.4 | 15.9 | 4821 |
| remote-tier | long | 1190 | 27 | 38.5 | 13.0 | 10349 |

Local tier, 2 concurrent requests: 47.3 gen tok/s aggregate, 5030 ms wall.

## Embedding (Qwen3-Embedding-0.6B)

- dim 1024; single query p50 45 ms, p95 121 ms
- 16-chunk batch 6705 ms (419 ms/chunk)
- tokenize('hello', add_special): ['hello', '<|endoftext|>'] (last-token pooling needs EOS)

## Reranker (Qwen3-Reranker-0.6B)

- 1 query x 12 passages: p50 13082 ms
- 0.179: How much is the tuition fee per semester? The tuition fee f
- 0.009: What is the fee for the bus service? The college bus fee is
- 0.007: Is the exam fee included in the tuition fee? No. The end-se
