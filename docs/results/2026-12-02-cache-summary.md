# Experiment results

- manifest: `runs/experiments/cache-20261202/manifest.tsv`
- agent: `core`
- git: `955c313`; judge: `claude-sonnet-5-5` (strict (result figures must be in key_numbers))
- Accuracy is over scored tasks (ungraded and over-budget tasks are excluded). An ADV task the judge refused to grade is ungraded unless its rule checks fail it (*Judge refusals* counts both). One L3 or ADV task is 6.25 pp of that level, one L1/L2 task 4.2 pp. Differences of one or two tasks are within run-to-run noise.
- Cost is estimated from `core/llm.py`'s price table; `Total $` adds the judge. *Cache hit* is the agent's cache-read input tokens over all its input tokens (uncached + cache writes + cache reads), the judge excluded.

## Overview

| Experiment | Arm | Accuracy | L1 | L2 | L3 | ADV | Judge refusals | $/task | Cache hit | Total $ (incl. judge) | p50 latency | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cache | sonnet-cache | 89.9% | 100.0% | 91.7% | 75.0% | 86.7% | 1 | $0.0453 | 69.1% | $3.926 | 11.9s |  |
| cache | sonnet | 91.0% | 100.0% | 95.8% | 75.0% | 85.7% | 2 | $0.0532 | 43.5% | $4.558 | 14.5s |  |

### Prompt caching: the control config re-run with conversation caching (Sonnet)

| Arm | Config | Accuracy | Δ acc | L1 | L2 | L3 | ADV | $/task | Cost vs control | Cache hit | p50 / p95 latency | Input read / written / uncached | Input tokens / task | Mean tool calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sonnet (control) | Sonnet, all features off | 91.0% | – | 100.0% | 95.8% | 75.0% | 85.7% | $0.0532 | 1.00× | 43.5% | 14.5s / 69.5s | 43% / 1% / 56% | 23,114 | 5.5 |
| sonnet-cache | Sonnet, all features off, conversation cached | 89.9% | -1.2 pp | 100.0% | 91.7% | 75.0% | 86.7% | $0.0453 | 0.85× | 69.1% | 11.9s / 63.0s | 69% / 14% / 17% | 24,556 | 5.7 |

_Total spend across all runs: $8.484._
