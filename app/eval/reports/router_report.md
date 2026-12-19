# Router Evaluation Report

- **Scenarios evaluated:** 500
- **Routing accuracy:** 94.8% (length-only baseline: 71.6%)
- **Cost vs always-cloud:** 37.07 INR vs 129.72 INR (**71.4% reduction**)
- **Latency (p50 / p95):** 8.53 s / 17.22 s (always-cloud p50: 17.22 s)
- **Repeat/paraphrase cache hit rate:** 93.3% ({'exact': 8, 'semantic': 6, 'miss': 1})
- **Flapping trace route flips:** 0 (raw threshold: 14)

## Confusion Matrix (gold -> predicted)

| Gold \ Pred | local_model | cloud_api | offline_fallback |
|---|---:|---:|---:|
| local_model | 320 | 13 | 0 |
| cloud_api | 13 | 129 | 0 |
| offline_fallback | 0 | 0 | 25 |
