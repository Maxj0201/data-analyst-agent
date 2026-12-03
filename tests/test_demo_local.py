"""scripts/demo-local.sh: refuses without a key, starts the API + UI, and stops both cleanly.

No API key is needed: a placeholder key and an unreachable ANTHROPIC_BASE_URL let the servers
start (nothing calls the model at startup) while guaranteeing no request can reach the real API.
"""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "demo-local.sh"

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="bash script"),
    pytest.mark.skipif(
        importlib.util.find_spec("streamlit") is None
        or importlib.util.find_spec("uvicorn") is None,
        reason="needs the API and UI dependencies",
    ),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env.update(extra)
    return env


def test_refuses_to_start_without_a_key() -> None:
    port = _free_port()
    res = subprocess.run(
        ["bash", str(SCRIPT), "--no-browser", "--api-port", str(port)],
        capture_output=True,
        text=True,
        env=_env(),
        timeout=30,
    )
    assert res.returncode == 2
    assert "ANTHROPIC_API_KEY is not set" in res.stderr and "nothing was started" in res.stderr
    assert not _listening(port)


def test_rejects_a_busy_port() -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        res = subprocess.run(
            ["bash", str(SCRIPT), "--no-browser", "--api-port", str(port)],
            capture_output=True,
            text=True,
            env=_env(ANTHROPIC_API_KEY="placeholder-not-a-key"),
            timeout=30,
        )
    assert res.returncode == 2 and f"port {port} is already in use" in res.stderr


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["ctrl-c", "sigterm"])
def test_starts_both_servers_and_stops_them(sig: signal.Signals) -> None:
    api, ui = _free_port(), _free_port()
    proc = subprocess.Popen(
        ["bash", str(SCRIPT), "--no-browser", "--api-port", str(api), "--ui-port", str(ui)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=_env(
            ANTHROPIC_API_KEY="placeholder-not-a-key",
            ANTHROPIC_BASE_URL="http://127.0.0.1:9",
        ),
        start_new_session=True,  # its own process group, like a terminal's foreground job
    )
    lines: list[str] = []
    reader = threading.Thread(target=lambda: lines.extend(proc.stdout or []), daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 120
        while not any("Ctrl-C stops" in ln for ln in lines):
            assert proc.poll() is None, "".join(lines)
            assert time.monotonic() < deadline, "not ready in 120s:\n" + "".join(lines)
            time.sleep(0.5)
        out = "".join(lines)
        assert "agent claude-sonnet-5-5, PII guard on, samples on" in out
        for n, q in enumerate(
            [
                "Which region has the highest MRR?",
                "What is total MRR by plan?",
                "Which churn reason is the most common?",
            ],
            start=1,
        ):
            assert f'{n}. "{q}"' in out
        with urllib.request.urlopen(f"http://127.0.0.1:{api}/datasets/samples") as r:  # noqa: S310
            assert any(s["name"] == "saas/subscriptions" for s in json.load(r))
        assert _listening(ui)

        # Ctrl-C reaches the whole foreground process group; SIGTERM only the script.
        if sig == signal.SIGINT:
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
        assert proc.wait(timeout=30) == 0
        reader.join(timeout=5)
        assert "demo-local: stopped" in "".join(lines)
        deadline = time.monotonic() + 10
        while (_listening(api) or _listening(ui)) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _listening(api) and not _listening(ui)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
