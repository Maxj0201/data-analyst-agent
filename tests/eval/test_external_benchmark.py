"""The opt-in `external` tasks: a vendored public dataset, generator-computed ground truth, and
a loader that keeps them out of the default 80-task benchmark."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from analyst_agent.eval.experiments import (
    ArmStats,
    ManifestRow,
    _same_tasks,
    level_counts,
)
from analyst_agent.eval.report import summarize
from analyst_agent.eval.schema import DEFAULT_BENCHMARK_ROOT, OPT_IN_TAGS, load_tasks, tag_problems
from tests.eval.test_generate import _load_generator

REPO = Path(__file__).resolve().parents[2]
EXTERNAL = DEFAULT_BENCHMARK_ROOT / "data" / "external"


def test_external_tasks_are_opt_in() -> None:
    default = load_tasks()
    assert len(default) == 80 and not any("external" in t.tags for t in default)
    ext = load_tasks(tags=["external"])
    assert Counter(t.difficulty for t in ext) == {"L1": 4, "L2": 4, "L3": 2}
    assert all({"external", "banking"} <= set(t.tags) for t in ext)
    assert not {t.id: p for t in ext if (p := tag_problems(t))}
    for t in ext:
        assert t.dataset == ["data/external/bank_marketing.csv"]
        assert all(p.is_file() for p in t.dataset_paths())
    # Other filters still apply on top of the opt-in tag, and a --task id opts one in.
    assert {t.difficulty for t in load_tasks(difficulties=["L3"], tags=["external"])} == {"L3"}
    assert [t.id for t in load_tasks(ids=["ext_bank_subscription_rate"])] == [
        "ext_bank_subscription_rate"
    ]
    # A tag shared with the default tasks does not pull external tasks in.
    assert not any("external" in t.tags for t in load_tasks(tags=["ratio"]))
    assert len(load_tasks(tags=["ratio", "external"])) > len(load_tasks(tags=["ratio"]))
    assert "external" in OPT_IN_TAGS
    assert level_counts(tags=["external"]) == {"L1": 4, "L2": 4, "L3": 2, "ADV": 0}
    assert level_counts() == {"L1": 24, "L2": 24, "L3": 16, "ADV": 16}


def test_vendored_file_is_small_licensed_and_pinned() -> None:
    gen = _load_generator()
    csv = EXTERNAL / gen.BANK_FILE
    assert csv.stat().st_size < 5 * 1024 * 1024
    licence = (EXTERNAL / "LICENSE.md").read_text()
    assert "CC BY 4.0" in licence and gen.BANK_SHA256 in licence
    assert "10.24432/C5K306" in licence


def test_a_changed_vendored_file_stops_generation(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    gen = _load_generator()
    src = tmp_path / "src"
    src.mkdir()
    data = (EXTERNAL / gen.BANK_FILE).read_bytes()
    (src / gen.BANK_FILE).write_bytes(data.replace(b'"yes"\n', b'"no"\n', 1))
    monkeypatch.setattr(gen, "EXTERNAL_SRC", src)
    with pytest.raises(gen.PlantedPatternError, match="changed"):
        gen.load_external(tmp_path / "out" / "data")


def test_regeneration_keeps_the_vendored_file(tmp_path: Path) -> None:
    """generate() deletes stale generated CSVs but never the vendored ones, also when writing
    into the repository itself (here: a copy of its layout)."""
    gen = _load_generator()
    out = tmp_path / "bench"
    shutil.copytree(DEFAULT_BENCHMARK_ROOT / "data", out / "data")
    stale = out / "data" / "ecommerce" / "stale.csv"
    stale.write_text("x\n")
    gen.generate(out)
    assert not stale.exists()
    assert (out / "data" / "external" / gen.BANK_FILE).read_bytes() == (
        EXTERNAL / gen.BANK_FILE
    ).read_bytes()
    assert len(list((out / "tasks" / "external").rglob("*.yaml"))) == 10


def test_ground_truth_matches_independent_sql() -> None:
    """The pandas ground truth agrees with plain SQL over the file as DuckDB (the agent's
    engine) reads it: yes/no columns become booleans there."""
    import duckdb

    tasks = {t.id: t for t in load_tasks(tags=["external"])}
    con = duckdb.connect()
    path = str(EXTERNAL / "bank_marketing.csv")
    con.execute(f"CREATE TABLE b AS SELECT * FROM read_csv_auto('{path}')")
    rate = con.execute("SELECT 100 * avg(y::INT) FROM b").fetchone()[0]
    assert rate == pytest.approx(tasks["ext_bank_subscription_rate"].expected.expected_value)
    jobs = con.execute(
        "SELECT job, round(100 * avg(y::INT), 2) FROM b GROUP BY job HAVING count(*) >= 100 "
        "ORDER BY 2 DESC LIMIT 3"
    ).fetchall()
    exp = tasks["ext_bank_top_jobs_by_rate"].expected.expected_rows
    assert [(r["job"], r["subscription_rate_pct"]) for r in exp] == jobs
    band = "CASE WHEN campaign >= 4 THEN '4 or more' ELSE campaign::VARCHAR END"  # noqa: S608
    got = dict(
        con.execute(f"SELECT {band}, round(100 * avg(y::INT), 2) FROM b GROUP BY 1").fetchall()
    )
    exp = tasks["ext_bank_rate_by_contacts"].expected.expected_rows
    assert {r["contacts"]: r["subscription_rate_pct"] for r in exp} == got


def _arm(tmp: Path, name: str, ids: list[str], tags: list[str] | None) -> ArmStats:
    rows = [
        {
            "task_id": i,
            "difficulty": "L1",
            "passed": True,
            "score": 1.0,
            "status": "ok",
            "score_details": {"method": "numeric"},
            "cost_usd": 0.01,
            "latency_s": 1.0,
            "tool_calls": 1,
            "critic_rounds": 0,
            "trace": [],
        }
        for i in ids
    ]
    meta = {"config": {"filters": {"tag": tags, "difficulty": None}}}
    role = "control" if name == "control" else "treatment"
    return ArmStats(
        ManifestRow("baseline", name, tmp / name, "cfg", role), summarize(rows), meta, rows
    )


def test_a_tagged_arm_against_an_untagged_control_is_marked(tmp_path: Path) -> None:
    control = _arm(tmp_path, "control", ["a", "b"], None)
    tagged = _arm(tmp_path, "haiku", ["ext_1"], ["external"])
    restricted = _same_tasks(control, [control, tagged])
    assert "no tasks in common: not comparable" in restricted.row.config
    same = _arm(tmp_path, "haiku", ["a"], ["ratio"])
    assert "(same 1 tasks)" in _same_tasks(control, [control, same]).row.config


def test_script_passes_tag_to_every_arm() -> None:
    env = {**os.environ, "PYTHON": sys.executable}
    env.pop("ANTHROPIC_API_KEY", None)
    out = subprocess.run(
        [
            "bash",
            str(REPO / "scripts" / "run_experiments.sh"),
            "--agent",
            "dry-run",
            "--print-commands",
            "--only",
            "baseline",
            "--tag",
            "external",
            "--out",
            "runs/x",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        cwd=REPO,
    ).stdout
    runs = [ln for ln in out.splitlines() if "analyst_agent.eval run" in ln]
    assert len(runs) == 2 and all("--tag external" in c for c in runs)
    assert "tasks tagged external" in out
    # The caps are priced on the 10 tagged tasks, not the 80.
    caps = [float(ln.split("cap $")[1].split()[0]) for ln in out.splitlines() if "cap $" in ln]
    assert caps and all(c < 2 for c in caps)
    assert json.loads(json.dumps(caps))  # plain floats
