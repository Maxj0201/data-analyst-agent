"""eval variance: per-level noise across N runs of one config, and the minimum detectable delta."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from analyst_agent.eval.cli import app
from analyst_agent.eval.variance import level_noise, mdd, render_variance, unstable_tasks, z_sum


def _row(tid: str, level: str, passed: bool, skipped: bool = False) -> dict[str, Any]:
    details: dict[str, Any] = {"method": "numeric"}
    if skipped:
        details = {"method": "adversarial", "skipped": True, "judge_refused": True}
    return {
        "task_id": tid,
        "difficulty": level,
        "passed": passed,
        "score": float(passed),
        "status": "ok",
        "score_details": details,
    }


def _run(tmp: Path, name: str, outcomes: dict[str, tuple[str, bool | None]]) -> Path:
    d = tmp / name
    d.mkdir()
    rows = [_row(t, lv, bool(p), skipped=p is None) for t, (lv, p) in outcomes.items()]
    (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


# Four L3 tasks over three runs: a stable pass, a stable fail, and two that flip in opposite
# directions so the L3 accuracy is 50% in every run.
RUNS = [
    {
        "a": ("L3", True),
        "b": ("L3", False),
        "c": ("L3", True),
        "d": ("L3", False),
        "x": ("L1", True),
    },
    {
        "a": ("L3", True),
        "b": ("L3", False),
        "c": ("L3", False),
        "d": ("L3", True),
        "x": ("L1", True),
    },
    {
        "a": ("L3", True),
        "b": ("L3", False),
        "c": ("L3", True),
        "d": ("L3", False),
        "x": ("L1", True),
    },
]


def _rows(outcomes: dict[str, tuple[str, bool | None]]) -> list[dict[str, Any]]:
    return [_row(t, lv, bool(p), skipped=p is None) for t, (lv, p) in outcomes.items()]


def test_per_task_noise_does_not_cancel_opposite_flips() -> None:
    noise = {n.level: n for n in level_noise([_rows(r) for r in RUNS])}
    l3 = noise["L3"]
    assert l3.accuracies == [0.5, 0.5, 0.5] and l3.std == 0.0  # the across-run std sees nothing
    # c and d each have outcomes (1,0,1) / (0,1,0): sample variance 1/3. s = sqrt(2/3) / 4.
    assert l3.task_std == pytest.approx(math.sqrt(2 / 3) / 4)
    assert noise["L1"].task_std == 0.0 and noise["L1"].common == 1
    assert unstable_tasks([_rows(r) for r in RUNS]) == {"L3": ["c", "d"]}


def test_mdd_formula() -> None:
    z = z_sum(0.05, 0.8)
    assert z == pytest.approx(1.959964 + 0.841621, abs=1e-5)
    one, vs_mean = mdd(0.1, 3)
    assert one == pytest.approx(z * math.sqrt(2) * 0.1)
    assert vs_mean == pytest.approx(z * 0.1 * math.sqrt(1 + 1 / 3))


def test_ungraded_tasks_are_left_out() -> None:
    runs = [
        {"a": ("ADV", True), "r": ("ADV", None)},
        {"a": ("ADV", True), "r": ("ADV", True)},
    ]
    (adv, _all) = level_noise([_rows(r) for r in runs])
    assert adv.graded == [1, 2] and adv.accuracies == [1.0, 1.0]
    assert adv.common == 1  # r is graded in only one run: not in the per-task estimate
    assert unstable_tasks([_rows(r) for r in runs]) == {}


def test_render_and_cli(tmp_path: Path) -> None:
    dirs = [_run(tmp_path, f"r{i}", r) for i, r in enumerate(RUNS)]
    md = render_variance(dirs)
    l3 = next(ln for ln in md.splitlines() if ln.startswith("| L3 |"))
    assert "50.0% / 50.0% / 50.0%" in l3 and "± 0.0 pp" in l3 and "| 2/4 |" in l3
    assert "- **L3** (2): c, d" in md
    assert "No task changed outcome at L1" in md
    with pytest.raises(ValueError):
        render_variance(dirs[:1])

    out = tmp_path / "docs" / "variance.md"
    res = CliRunner().invoke(app, ["variance", *map(str, dirs), "--out", str(out), "--title", "T"])
    assert res.exit_code == 0, res.output
    assert out.read_text().startswith("# T\n")
    bad = CliRunner().invoke(app, ["variance", str(dirs[0]), str(tmp_path / "missing")])
    assert bad.exit_code != 0 and "no results.jsonl" in bad.output
