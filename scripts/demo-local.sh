#!/usr/bin/env bash
# Local live demo without Docker: start the API (uvicorn) and the Streamlit UI from this checkout,
# with the bundled sample datasets on, Sonnet as the agent and the PII output guard on. Wait until
# both are healthy, open the browser, and print the demo questions in the order to click them
# (docs/assets/demo-script.md). Ctrl-C stops both.
#
#   export ANTHROPIC_API_KEY=...        # read from the environment only; never from a file
#   scripts/demo-local.sh
#   scripts/demo-local.sh --no-browser --api-port 8100 --ui-port 8600
#
# Other AGENT_* flags pass through from the shell, e.g. the demo script's approval gate:
#   AGENT_APPROVAL_ENABLED=true AGENT_APPROVAL_ROW_THRESHOLD=0 scripts/demo-local.sh
# Needs the dev environment: uv sync (the API and UI dependencies are in the default groups).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

API_PORT=8000
UI_PORT=8501
BROWSER=true
TIMEOUT_S=90

usage() { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "demo-local: $*" >&2; exit 2; }

while [[ $# -gt 0 ]]; do
  case $1 in
    --api-port) [[ $# -ge 2 ]] || die "--api-port needs a value"; API_PORT=$2; shift 2 ;;
    --ui-port) [[ $# -ge 2 ]] || die "--ui-port needs a value"; UI_PORT=$2; shift 2 ;;
    --no-browser) BROWSER=false; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done
[[ $API_PORT =~ ^[0-9]+$ && $UI_PORT =~ ^[0-9]+$ ]] || die "ports must be numbers"

if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
  die "ANTHROPIC_API_KEY is not set. Export it in this shell first (read -rs works:
            read -rs ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY); nothing was started."
fi

port_busy() { (exec 3<> "/dev/tcp/127.0.0.1/$1") 2> /dev/null; }
for p in "$API_PORT" "$UI_PORT"; do
  port_busy "$p" && die "port $p is already in use (another demo? scripts/demo.sh --down?)"
done

# The venv's interpreter directly, not `uv run`: no wrapper process between the signal and the
# servers, so stopping is one kill per server.
PY="$(uv run --no-sync python -c 'import sys; print(sys.executable)')" \
  || die "no Python environment; run: uv sync"
"$PY" -c "import uvicorn, streamlit" 2> /dev/null \
  || die "uvicorn / streamlit not installed in $PY; run: uv sync"

LOGS="$(mktemp -d "${TMPDIR:-/tmp}/demo-local.XXXXXX")"
pids=()
stopping=false
stop() {
  $stopping && return
  stopping=true
  local p
  for p in ${pids[@]+"${pids[@]}"}; do kill -TERM "$p" 2> /dev/null || true; done
  for _ in $(seq 1 50); do
    local alive=false
    for p in ${pids[@]+"${pids[@]}"}; do kill -0 "$p" 2> /dev/null && alive=true; done
    $alive || break
    sleep 0.2
  done
  for p in ${pids[@]+"${pids[@]}"}; do kill -KILL "$p" 2> /dev/null || true; done
  wait 2> /dev/null || true
  echo "demo-local: stopped (logs in $LOGS)"
}
trap stop EXIT
trap 'exit 0' INT TERM

export AGENT_SAMPLES_ENABLED=true
export AGENT_MODEL=claude-sonnet-5-5
export AGENT_PII_GUARD_ENABLED=true

"$PY" -m uvicorn analyst_agent.api.app:app --host 127.0.0.1 --port "$API_PORT" \
  > "$LOGS/api.log" 2>&1 &
pids+=($!)
AGENT_API_URL="http://127.0.0.1:$API_PORT" "$PY" -m streamlit run frontend/app.py \
  --server.address 127.0.0.1 --server.port "$UI_PORT" --server.headless true \
  --browser.gatherUsageStats false > "$LOGS/ui.log" 2>&1 &
pids+=($!)

wait_for() {  # url name log
  local deadline=$((SECONDS + TIMEOUT_S)) p
  until curl -fsS "$1" > /dev/null 2>&1; do
    for p in ${pids[@]+"${pids[@]}"}; do
      kill -0 "$p" 2> /dev/null || { tail -n 30 "$3" >&2; die "$2 exited during startup"; }
    done
    ((SECONDS < deadline)) || { tail -n 30 "$3" >&2; die "$2 not healthy after ${TIMEOUT_S}s"; }
    sleep 0.5
  done
}
API_URL="http://127.0.0.1:$API_PORT"
UI_URL="http://localhost:$UI_PORT"
wait_for "$API_URL/healthz" API "$LOGS/api.log"
wait_for "http://127.0.0.1:$UI_PORT/_stcore/health" UI "$LOGS/ui.log"

# The example questions as the UI shows them (src/analyst_agent/api/samples.py), in order.
questions="$(curl -fsS "$API_URL/datasets/samples" | "$PY" -c '
import json, sys
for s in json.load(sys.stdin):
    if s["name"] == "saas/subscriptions":
        print("\n".join(s["questions"]))
')"
[[ -n $questions ]] || die "the API lists no SaaS subscriptions sample; see $LOGS/api.log"
q() { sed -n "${1}p" <<< "$questions"; }

cat << EOF

demo-local: ready (agent claude-sonnet-5-5, PII guard on, samples on)
  UI   $UI_URL
  API  $API_URL   (logs: $LOGS)

Click in this order (sidebar sample: SaaS subscriptions; docs/assets/demo-script.md):
  1. "$(q 1)"
     Ask, then follow ROUTE / PLAN / CRITIC and the Report tab. With
     AGENT_APPROVAL_ENABLED=true AGENT_APPROVAL_ROW_THRESHOLD=0, Approve the SQL card.
  2. "$(q 2)"
     A grouped answer: the table and chart in the Report tab, then the Cost & tokens tab.
  3. "$(q 3)"
     Then the span tree in a terminal: uv run analyst-agent trace ls, then trace show <run_id>
     (start the demo with AGENT_TRACE_STORE_ENABLED=true for this).

Ctrl-C stops the API and the UI.
EOF

if $BROWSER; then
  if command -v open > /dev/null 2>&1; then open "$UI_URL" || true
  elif command -v xdg-open > /dev/null 2>&1; then xdg-open "$UI_URL" > /dev/null 2>&1 || true
  fi
fi

# Run until Ctrl-C, or until either server exits on its own.
while :; do
  for p in ${pids[@]+"${pids[@]}"}; do
    if ! kill -0 "$p" 2> /dev/null; then
      echo "demo-local: a server exited; last log lines:" >&2
      tail -n 20 "$LOGS"/*.log >&2
      exit 1
    fi
  done
  sleep 1
done
