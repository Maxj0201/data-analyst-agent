"""Run-to-run noise of one configuration, from N runs of it (``eval variance``).

Given N runs of the same config on the same tasks (e.g. the Sonnet control and its replicates),
report per level the accuracy of each run, its mean ± sample standard deviation across runs, and
the minimum detectable delta (MDD): the smallest accuracy difference that a two-sided test at
``alpha`` would detect with probability ``power`` at that noise.

The MDD uses the per-task noise ``s``, not the across-run std. Each task passes with its own
probability ``p_i``; one run's level accuracy then has variance ``sum p_i (1 - p_i) / n^2`` over
the level's ``n`` tasks. The sample variance of a task's 0/1 outcomes across the N runs is an
unbiased estimate of ``p_i (1 - p_i)``, so ``s = sqrt(sum var_i) / n`` pools all tasks. With 2 or
3 runs the across-run std of the level accuracy is far less stable: tasks that flip in opposite
directions cancel (6 L3 flips, 3 each way, give std 0). Two MDDs are given:

- **one run vs one run**: ``(z_{1-alpha/2} + z_{power}) * sqrt(2) * s``, the case of every arm
  in the README (one treatment run against one control run);
- **one run vs the mean of the N controls**: ``(z_{1-alpha/2} + z_{power}) * s * sqrt(1 + 1/N)``.

Tasks are treated as independent, and ``s`` comes from N runs, so read the MDD as an order of
magnitude. The tasks whose outcome differs between runs are listed: they are the noise.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analyst_agent.eval.report import is_skipped
from analyst_agent.eval.runner import load_results
from analyst_agent.eval.schema import DIFFICULTIES

ALL = "All"


@dataclass(frozen=True)
class LevelNoise:
    level: str
    accuracies: list[float]  # one per run (graded tasks only)
    graded: list[int]  # graded tasks per run

    @property
    def mean(self) -> float:
        return statistics.fmean(self.accuracies)

    @property
    def std(self) -> float:
        return statistics.stdev(self.accuracies) if len(self.accuracies) > 1 else 0.0

    task_var: float = 0.0  # sum over tasks graded in every run of the 0/1 outcome variance
    common: int = 0  # tasks graded in every run

    @property
    def tasks(self) -> float:
        """Mean graded tasks per run: what one task is worth (100 / tasks pp)."""
        return statistics.fmean(self.graded)

    @property
    def task_std(self) -> float:
        """Std of one run's level accuracy from the per-task noise (see the module docstring)."""
        return math.sqrt(self.task_var) / self.common if self.common else 0.0


def z_sum(alpha: float, power: float) -> float:
    nd = statistics.NormalDist()
    return nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)


def mdd(
    std: float, n_controls: int, alpha: float = 0.05, power: float = 0.8
) -> tuple[float, float]:
    """(one run vs one run, one run vs the mean of ``n_controls`` runs), in accuracy units."""
    z = z_sum(alpha, power)
    return z * math.sqrt(2) * std, z * std * math.sqrt(1 + 1 / n_controls)


def _graded(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if not is_skipped(r)]


def _outcomes(runs: list[list[dict[str, Any]]]) -> dict[str, tuple[str, list[int]]]:
    """task id -> (level, 0/1 outcome per run), for tasks graded in every run."""
    by_run = [{r["task_id"]: r for r in rows} for rows in runs]
    common = set.intersection(*(set(m) for m in by_run)) if by_run else set()
    out = {}
    for tid in sorted(common):
        rs = [m[tid] for m in by_run]
        if not any(is_skipped(r) for r in rs):
            out[tid] = (rs[0]["difficulty"], [int(bool(r["passed"])) for r in rs])
    return out


def level_noise(runs: list[list[dict[str, Any]]]) -> list[LevelNoise]:
    outcomes = _outcomes(runs)
    out = []
    for level in (*DIFFICULTIES, ALL):
        accs, graded = [], []
        for rows in runs:
            g = _graded([r for r in rows if level == ALL or r["difficulty"] == level])
            if g:
                accs.append(sum(bool(r["passed"]) for r in g) / len(g))
                graded.append(len(g))
        if len(accs) != len(runs):
            continue
        per_task = [o for lv, o in outcomes.values() if level == ALL or lv == level]
        var = sum(statistics.variance(o) for o in per_task) if len(runs) > 1 else 0.0
        out.append(LevelNoise(level, accs, graded, var, len(per_task)))
    return out


def unstable_tasks(runs: list[list[dict[str, Any]]]) -> dict[str, list[str]]:
    """Per level, the tasks graded in every run whose pass/fail differs between runs."""
    out: dict[str, list[str]] = {}
    for tid, (level, o) in _outcomes(runs).items():
        if len(set(o)) > 1:
            out.setdefault(level, []).append(tid)
    return out


def _pp(x: float) -> str:
    return f"{100 * x:.1f}"


def render_variance(
    run_dirs: list[Path], alpha: float = 0.05, power: float = 0.8, title: str | None = None
) -> str:
    if len(run_dirs) < 2:
        raise ValueError("eval variance needs at least 2 runs of the same config")
    runs = [load_results(d) for d in run_dirs]
    noise = level_noise(runs)
    flips = unstable_tasks(runs)
    n = len(runs)
    z = z_sum(alpha, power)
    lines = [
        f"# {title or f'Run-to-run variance ({n} runs of one config)'}",
        "",
        "Runs (same config, same tasks):",
        "",
        *[f"- `{d}`: {len(rows)} tasks" for d, rows in zip(run_dirs, runs, strict=True)],
        "",
    ]
    ids = [{r["task_id"] for r in rows} for rows in runs]
    if any(i != ids[0] for i in ids):
        lines += [
            "> **Warning:** the runs do not cover the same tasks, so their accuracies are not "
            "comparable. The per-task columns use only the tasks graded in every run.",
            "",
        ]
    lines += [
        f"Accuracy is over graded tasks. *Mean ± std* is across the {n} runs. *Per-task std* is "
        "the noise of one run's accuracy estimated from the tasks' own pass/fail variation "
        f"across runs (tasks graded in all {n} runs; it does not cancel flips in opposite "
        f"directions the way the across-run std does). *MDD* is the minimum detectable delta at "
        f"alpha {alpha:g} (two-sided) and {power:.0%} power from the per-task std: "
        f"{z:.2f} × √2 × std for one treatment run against one control run, "
        f"{z:.2f} × std × √(1 + 1/{n}) against the mean of these {n} runs. Tasks are treated as "
        f"independent and {n} runs is few, so read the MDD as an order of magnitude.",
        "",
        "| Level | Accuracy per run | Mean ± std across runs | Per-task std | One task | "
        f"MDD, 1 run vs 1 run | MDD, 1 run vs mean of {n} | Tasks that changed outcome |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ln in noise:
        one, vs_mean = mdd(ln.task_std, n, alpha, power)
        task_pp = 1 / ln.tasks
        changed = (
            sum(len(v) for v in flips.values()) if ln.level == ALL else len(flips.get(ln.level, []))
        )
        lines.append(
            f"| {ln.level} | {' / '.join(_pp(a) + '%' for a in ln.accuracies)} | "
            f"{_pp(ln.mean)}% ± {_pp(ln.std)} pp | {_pp(ln.task_std)} pp | {_pp(task_pp)} pp | "
            f"{_pp(one)} pp ({one / task_pp:.1f} tasks) | "
            f"{_pp(vs_mean)} pp ({vs_mean / task_pp:.1f} tasks) | {changed}/{ln.common} |"
        )
    lines += ["", "## Tasks whose outcome changed between runs", ""]
    if not flips:
        lines.append("None: every task graded in all runs passed or failed in all of them.")
    for level in DIFFICULTIES:
        if level in flips:
            lines.append(f"- **{level}** ({len(flips[level])}): " + ", ".join(flips[level]))
    zero = [ln.level for ln in noise if ln.task_var == 0 and ln.level != ALL]
    if zero:
        lines += [
            "",
            f"No task changed outcome at {', '.join(zero)} in these runs, so the MDD there is 0. "
            "That says those tasks are stable, not that any difference there is real: one task "
            "that flips in a later run would change it.",
        ]
    return "\n".join(lines) + "\n"
