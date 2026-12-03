# Experiment results

- manifest: `runs/experiments/hybrid08-20261203/manifest.tsv`
- agent: `core`
- git: `92303aa`; judge: `claude-sonnet-5-5` (strict (result figures must be in key_numbers))
- Accuracy is over scored tasks (ungraded and over-budget tasks are excluded). An ADV task the judge refused to grade is ungraded unless its rule checks fail it (*Judge refusals* counts both). One L3 or ADV task is 6.25 pp of that level, one L1/L2 task 4.2 pp. Differences of one or two tasks are within run-to-run noise.
- Cost is estimated from `core/llm.py`'s price table; `Total $` adds the judge. *Cache hit* is the agent's cache-read input tokens over all its input tokens (uncached + cache writes + cache reads), the judge excluded.

## Overview

| Experiment | Arm | Accuracy | L1 | L2 | L3 | ADV | Judge refusals | $/task | Cache hit | Total $ (incl. judge) | p50 latency | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| semantic | semantic-hybrid-w0.8 | 87.3% | 100.0% | 91.7% | 62.5% | 86.7% | 1 | $0.0474 | 69.0% | $4.095 | 15.2s |  |
| semantic | sonnet | 91.0% | 100.0% | 95.8% | 75.0% | 85.7% | 2 | $0.0532 | 43.5% | $4.558 | 14.5s |  |

### Semantic layer: off vs bm25 / embedding / hybrid (Sonnet)

| Arm | Config | Accuracy | Δ acc | L1 | L2 | L3 | ADV | $/task | Cost vs control | Cache hit | p50 / p95 latency | Layer on | Metrics retrieved | Retrieval errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sonnet (control) | Sonnet, all features off | 91.0% | – | 100.0% | 95.8% | 75.0% | 85.7% | $0.0532 | 1.00× | 43.5% | 14.5s / 69.5s | 0.0% | – | – |
| semantic-hybrid-w0.8 | semantic layer, hybrid, weight 0.8 | 87.3% | -3.7 pp | 100.0% | 91.7% | 62.5% | 86.7% | $0.0474 | 0.89× | 69.0% | 15.2s / 75.8s | 100.0% | 2.4 | 0.0% |

_Total spend across all runs: $8.653._
