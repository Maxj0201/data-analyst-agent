# Experiment results

- manifest: `runs/experiments/hybrid-sweep-20261202/manifest.tsv`
- agent: `core`
- git: `3bb90b5`; judge: `claude-sonnet-5-5` (strict (result figures must be in key_numbers))
- Accuracy is over scored tasks (ungraded and over-budget tasks are excluded). An ADV task the judge refused to grade is ungraded unless its rule checks fail it (*Judge refusals* counts both). One L3 or ADV task is 6.25 pp of that level, one L1/L2 task 4.2 pp. Differences of one or two tasks are within run-to-run noise.
- Cost is estimated from `core/llm.py`'s price table; `Total $` adds the judge. *Cache hit* is the agent's cache-read input tokens over all its input tokens (uncached + cache writes + cache reads), the judge excluded.

## Overview

| Experiment | Arm | Accuracy | L1 | L2 | L3 | ADV | Judge refusals | $/task | Cache hit | Total $ (incl. judge) | p50 latency | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid-sweep | hybrid-w0.2 | 70.0% | – | 91.7% | 37.5% | – | 0 | $0.0708 | 67.9% | $3.109 | 18.7s | L2/L3 tasks only |
| hybrid-sweep | hybrid-w0.35 | 70.0% | – | 91.7% | 37.5% | – | 0 | $0.0658 | 67.9% | $2.903 | 19.5s | L2/L3 tasks only |
| hybrid-sweep | hybrid-w0.65 | 75.0% | – | 91.7% | 50.0% | – | 0 | $0.0745 | 69.0% | $3.263 | 20.4s | L2/L3 tasks only |
| hybrid-sweep | hybrid-w0.8 | 82.5% | – | 95.8% | 62.5% | – | 0 | $0.0675 | 67.1% | $2.980 | 19.2s | L2/L3 tasks only |
| hybrid-sweep | sonnet | 91.0% | 100.0% | 95.8% | 75.0% | 85.7% | 2 | $0.0532 | 43.5% | $4.558 | 14.5s |  |

### Semantic hybrid weight sweep (Sonnet, L2 + L3 tasks)

| Arm | Config | Accuracy | Δ acc | L1 | L2 | L3 | ADV | $/task | Cost vs control | Cache hit | p50 / p95 latency | Layer on | Metrics retrieved | Retrieval errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sonnet (control) | Sonnet, all features off (same 40 tasks) | 87.5% | – | – | 95.8% | 75.0% | – | $0.0810 | 1.00× | 38.0% | 18.8s / 88.8s | 0.0% | – | – |
| hybrid-w0.2 | semantic layer, hybrid, weight 0.2 | 70.0% | -17.5 pp | – | 91.7% | 37.5% | – | $0.0708 | 0.87× | 67.9% | 18.7s / 75.5s | 100.0% | 3.4 | 0.0% |
| hybrid-w0.35 | semantic layer, hybrid, weight 0.35 | 70.0% | -17.5 pp | – | 91.7% | 37.5% | – | $0.0658 | 0.81× | 67.9% | 19.5s / 83.3s | 100.0% | 3.4 | 0.0% |
| hybrid-w0.65 | semantic layer, hybrid, weight 0.65 | 75.0% | -12.5 pp | – | 91.7% | 50.0% | – | $0.0745 | 0.92× | 69.0% | 20.4s / 90.5s | 100.0% | 3.4 | 0.0% |
| hybrid-w0.8 | semantic layer, hybrid, weight 0.8 | 82.5% | -5.0 pp | – | 95.8% | 62.5% | – | $0.0675 | 0.83× | 67.1% | 19.2s / 89.8s | 100.0% | 3.4 | 0.0% |

_Notes: hybrid-w0.2: L2/L3 tasks only; hybrid-w0.35: L2/L3 tasks only; hybrid-w0.65: L2/L3 tasks only; hybrid-w0.8: L2/L3 tasks only._

_Total spend across all runs: $16.813._
