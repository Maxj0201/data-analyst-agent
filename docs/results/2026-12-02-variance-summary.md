# Experiment results

- manifest: `runs/experiments/variance-20261202/manifest.tsv`
- agent: `core`
- git: `3bb90b5`; judge: `claude-sonnet-5-5` (strict (result figures must be in key_numbers))
- Accuracy is over scored tasks (ungraded and over-budget tasks are excluded). An ADV task the judge refused to grade is ungraded unless its rule checks fail it (*Judge refusals* counts both). One L3 or ADV task is 6.25 pp of that level, one L1/L2 task 4.2 pp. Differences of one or two tasks are within run-to-run noise.
- Cost is estimated from `core/llm.py`'s price table; `Total $` adds the judge. *Cache hit* is the agent's cache-read input tokens over all its input tokens (uncached + cache writes + cache reads), the judge excluded.

## Overview

| Experiment | Arm | Accuracy | L1 | L2 | L3 | ADV | Judge refusals | $/task | Cache hit | Total $ (incl. judge) | p50 latency | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| replicate | sonnet-replicate | 85.0% | 100.0% | 91.7% | 56.2% | 81.2% | 1 | $0.0412 | 68.7% | $3.594 | 12.2s |  |
| replicate | sonnet | 91.0% | 100.0% | 95.8% | 75.0% | 85.7% | 2 | $0.0532 | 43.5% | $4.558 | 14.5s |  |

### Control replicate: the control config run again (Sonnet)

| Arm | Config | Accuracy | Δ acc | L1 | L2 | L3 | ADV | $/task | Cost vs control | Cache hit | p50 / p95 latency | Mean tool calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sonnet (control) | Sonnet, all features off | 91.0% | – | 100.0% | 95.8% | 75.0% | 85.7% | $0.0532 | 1.00× | 43.5% | 14.5s / 69.5s | 5.5 |
| sonnet-replicate | Sonnet, all features off (replicate) | 85.0% | -6.0 pp | 100.0% | 91.7% | 56.2% | 81.2% | $0.0412 | 0.77× | 68.7% | 12.2s / 53.1s | 5.5 |

_Total spend across all runs: $8.152._
