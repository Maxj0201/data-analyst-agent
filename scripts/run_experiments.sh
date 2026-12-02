#!/usr/bin/env bash
# Run the benchmark experiments (docs/eval-runbook.md) and write runs/summary.md.
#
#   scripts/run_experiments.sh --agent dry-run --yes        # free end-to-end check, no API calls
#   scripts/run_experiments.sh                              # real models, all 80 tasks, judge on
#   scripts/run_experiments.sh --only semantic --control runs/experiments/<stamp>/sonnet/<run>
#   scripts/run_experiments.sh --only adv --control <run>   # 16 ADV tasks, PII guard on
#   scripts/run_experiments.sh --only cache --control <run> # control config re-run (caching)
#   scripts/run_experiments.sh --only replicate --control <run>     # another control run (noise)
#   scripts/run_experiments.sh --only opus --control <run>          # Opus, all features off
#   scripts/run_experiments.sh --only hybrid-sweep --control <run>  # hybrid weights, L2 + L3
#
# Every arm is one `python -m analyst_agent.eval run` (over all tasks, except the ADV-only
# `adv` experiment and the L2 + L3 `hybrid-sweep`) with every AGENT_* feature
# flag pinned (a local .env cannot leak into a comparison) and a --budget-usd cap of
# (estimate from core/llm.py's price table) x --cap-factor. The Sonnet baseline is the shared
# control of experiments 2-5 and runs once.
#
# On macOS the whole run is wrapped in `caffeinate -i`: an idle sleep mid-run stalls every task
# in flight (the 2026-11-14 semantic arms lost 8 tasks to timeouts that way). The eval runner
# also records any host sleep it detects in meta.json and the summary notes.
set -euo pipefail

# Re-exec under caffeinate once (not for --help / --print-commands, which run nothing).
# NO_CAFFEINATE=1 opts out. caffeinate -i blocks idle sleep only: closing the lid on battery
# still sleeps the Mac.
if [[ $(uname -s) == Darwin && -z ${RUN_EXPERIMENTS_CAFFEINATED:-} && -z ${NO_CAFFEINATE:-} ]] \
  && command -v caffeinate >/dev/null 2>&1 \
  && [[ " $* " != *" --print-commands "* && " $* " != *" -h "* && " $* " != *" --help "* ]]; then
  echo "keeping the Mac awake for the run (caffeinate -i)" >&2
  RUN_EXPERIMENTS_CAFFEINATED=1 exec caffeinate -i bash "$0" "$@"
fi

usage() {
  cat <<'EOF'
Usage: scripts/run_experiments.sh [options]

Options:
  --agent core|dry-run   core = real models (needs ANTHROPIC_API_KEY; the LLM judge grades
                         L3 and ADV). dry-run = scripted offline LLM, no API calls. [core]
  --only EXP             run only this experiment; repeatable. One of: baseline critic semantic
                         routing structured adv cache replicate opus hybrid-sweep. [baseline
                         to adv] adv = the 16 ADV tasks with the PII output guard on
                         (AGENT_PII_GUARD_ENABLED=true), else the control config; its table
                         compares against the control's same 16 tasks. Opt-in only:
                         cache = the control config re-run at this commit, to compare $/task and
                         cache hit rate with an older --control. replicate = the control config
                         again, as arm sonnet-replicate (run-to-run noise: eval variance).
                         opus = Opus as the agent, all features off. hybrid-sweep = the hybrid
                         semantic layer at each --hybrid-weights value, L2 + L3 tasks only
  --control RUN_DIR      reuse an existing Sonnet-baseline run as the control of experiments
                         2-5 instead of running it again
  --cap-factor F         per-arm --budget-usd = estimate x F [1.5]
  --budget-usd USD       fixed per-arm cap instead of the estimate (0 = start no task)
  --max-total-usd USD    stop starting new arms once the total spend reaches this
                         [sum of the per-arm caps]
  --haiku MODEL          [claude-haiku-5-5]
  --sonnet MODEL         [claude-sonnet-5-5]
  --opus MODEL           [claude-opus-5-5]
  --hybrid-weights "W.." AGENT_SEMANTIC_HYBRID_WEIGHT values of hybrid-sweep [0.2 0.35 0.65 0.8]
  --judge-model MODEL    judge for every arm, fixed so arms are comparable [claude-sonnet-5-5]
  --judge-samples N      L3 judge calls per task (eval run --judge-samples); use the same N as
                         the control's run [1]
  --concurrency N        tasks in parallel per arm [4]
  --timeout S            per-task timeout, seconds [600]
  --limit N              stratified sample of N tasks (smoke test) [all 80]
  --tag TAG              only tasks with this tag, in every arm (eval run --tag); repeatable,
                         any-of. Opt-in tags select tasks the default 80 leave out:
                         --tag external = the 10 tasks over the public bank-marketing data.
                         Run the control with the same --tag (no --control), or the summary
                         marks the control "not comparable"
  --out DIR              run directories + manifest [runs/experiments/<UTC stamp>]
  --resume DIR           continue an interrupted invocation in DIR (an earlier --out): each
                         arm with a run there is resumed with `eval run --resume` (scored
                         tasks skipped, nothing paid twice), the others start fresh. Use the
                         same --only / --limit / --haiku / --sonnet / --judge-model as before;
                         raise --cap-factor or --budget-usd if an arm stopped at its cap
  --batch                send each run's judge calls as one Message Batch (half price; falls
                         back to direct calls when unsupported); estimates price it the same
  --summary PATH         comparison tables [runs/summary.md]
  --print-commands       print the eval commands for each arm and exit (runs nothing)
  -y, --yes              do not ask for confirmation before spending money
  -h, --help             show this help

Environment: PYTHON (default "uv run python") is the interpreter used for every command.
On macOS the run is wrapped in `caffeinate -i` (idle sleep blocked); NO_CAFFEINATE=1 opts out.
EOF
}

AGENT=core
ONLY=()
CONTROL_DIR=""
CAP_FACTOR=1.5
FIXED_BUDGET=""
MAX_TOTAL=""
HAIKU=claude-haiku-5-5
SONNET=claude-sonnet-5-5
OPUS=claude-opus-5-5
HYBRID_WEIGHTS="0.2 0.35 0.65 0.8"
JUDGE=claude-sonnet-5-5
JUDGE_SAMPLES=1
CONCURRENCY=4
TIMEOUT=600
LIMIT=""
TAGS=()
OUT=""
SUMMARY=runs/summary.md
PRINT_ONLY=0
YES=0
RESUME=0
BATCH_ARGS=()

die() { echo "error: $*" >&2; exit 2; }
# bash 3.2 (macOS /bin/bash) has no mapfile, and with set -u it rejects "${a[@]}" on an empty
# array: hence lines_into and the ${a[@]+"${a[@]}"} expansions below.
lines_into() {  # $1 = array name; stdin, one element per line (mapfile -t)
  local _line
  eval "$1=()"
  while IFS= read -r _line; do eval "$1+=(\"\$_line\")"; done
}
need() { [[ $# -ge 2 && -n "$2" ]] || die "$1 needs a value"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --agent) need "$@"; AGENT=$2; shift 2 ;;
    --only) need "$@"; ONLY+=("$2"); shift 2 ;;
    --control) need "$@"; CONTROL_DIR=$2; shift 2 ;;
    --cap-factor) need "$@"; CAP_FACTOR=$2; shift 2 ;;
    --budget-usd) need "$@"; FIXED_BUDGET=$2; shift 2 ;;
    --max-total-usd) need "$@"; MAX_TOTAL=$2; shift 2 ;;
    --haiku) need "$@"; HAIKU=$2; shift 2 ;;
    --sonnet) need "$@"; SONNET=$2; shift 2 ;;
    --opus) need "$@"; OPUS=$2; shift 2 ;;
    --hybrid-weights) need "$@"; HYBRID_WEIGHTS=$2; shift 2 ;;
    --judge-model) need "$@"; JUDGE=$2; shift 2 ;;
    --judge-samples) need "$@"; JUDGE_SAMPLES=$2; shift 2 ;;
    --concurrency) need "$@"; CONCURRENCY=$2; shift 2 ;;
    --timeout) need "$@"; TIMEOUT=$2; shift 2 ;;
    --limit) need "$@"; LIMIT=$2; shift 2 ;;
    --tag) need "$@"; TAGS+=("$2"); shift 2 ;;
    --out) need "$@"; OUT=$2; shift 2 ;;
    --resume) need "$@"; OUT=$2; RESUME=1; shift 2 ;;
    --batch) BATCH_ARGS=(--batch); shift ;;
    --summary) need "$@"; SUMMARY=$2; shift 2 ;;
    --print-commands) PRINT_ONLY=1; shift ;;
    -y|--yes) YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option $1" ;;
  esac
done

[[ $AGENT == core || $AGENT == dry-run ]] || die "--agent must be core or dry-run"
[[ $JUDGE_SAMPLES =~ ^[1-9][0-9]*$ ]] || die "--judge-samples must be a positive integer"
EXPERIMENTS=(baseline critic semantic routing structured adv cache replicate opus hybrid-sweep)
for e in ${ONLY[@]+"${ONLY[@]}"}; do
  [[ " ${EXPERIMENTS[*]} " == *" $e "* ]] || die "unknown experiment '$e'"
done
# cache and replicate repeat the control config, opus and hybrid-sweep are follow-ups: they run
# only when asked for.
[[ ${#ONLY[@]} -gt 0 ]] || ONLY=(baseline critic semantic routing structured adv)
selected() { [[ " ${ONLY[*]} " == *" $1 "* ]]; }
if [[ -n $CONTROL_DIR ]]; then
  [[ -f $CONTROL_DIR/results.jsonl ]] || die "--control $CONTROL_DIR has no results.jsonl"
fi
if [[ $RESUME == 1 ]]; then
  [[ -d $OUT ]] || die "--resume $OUT: no such directory"
fi

read -r -a PY <<< "${PYTHON:-uv run python}"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-runs/experiments/$STAMP}

# Pinned for every arm; each arm overrides a few of these.
BASE_ENV=(
  "AGENT_MODEL=$SONNET"
  "AGENT_CRITIC_MODEL="
  "AGENT_MAX_CRITIC_ROUNDS=2"
  "AGENT_ROUTING_ENABLED=false"
  "AGENT_MODEL_L1="
  "AGENT_MODEL_L2="
  "AGENT_MODEL_L3="
  "AGENT_SEMANTIC_LAYER_ENABLED=false"
  "AGENT_SEMANTIC_BACKEND=bm25"
  "AGENT_SEMANTIC_HYBRID_WEIGHT=0.5"
  "AGENT_STRUCTURED_REPORT_ENABLED=false"
  "AGENT_MEMORY_ENABLED=false"
  "AGENT_APPROVAL_ENABLED=false"
  "AGENT_PII_GUARD_ENABLED=false"
  "AGENT_JUDGE_MODEL=$JUDGE"
)

# ---- the plan: experiment | arm | role | config label | env overrides (space-separated)
#      | task selection (extra `eval run` args, space-separated; empty = all tasks)
ARMS=()
add() { ARMS+=("$1|$2|$3|$4|$5|${6:-}"); }
if selected baseline; then
  add baseline haiku treatment "Haiku, all features off" "AGENT_MODEL=$HAIKU"
fi
NEED_CONTROL=0
for e in "${EXPERIMENTS[@]}"; do selected "$e" && NEED_CONTROL=1; done
if [[ $NEED_CONTROL == 1 && -z $CONTROL_DIR ]]; then
  add baseline sonnet control "Sonnet, all features off" ""
fi
if selected critic; then
  add critic critic-off treatment "AGENT_MAX_CRITIC_ROUNDS=0" "AGENT_MAX_CRITIC_ROUNDS=0"
fi
if selected semantic; then
  for b in bm25 embedding hybrid; do
    add semantic "semantic-$b" treatment "semantic layer, $b" \
      "AGENT_SEMANTIC_LAYER_ENABLED=true AGENT_SEMANTIC_BACKEND=$b"
  done
fi
if selected routing; then
  add routing routing-on treatment "routing: L1 Haiku, L2/L3 Sonnet" \
    "AGENT_ROUTING_ENABLED=true AGENT_MODEL_L1=$HAIKU AGENT_MODEL_L2=$SONNET AGENT_MODEL_L3=$SONNET"
fi
if selected structured; then
  add structured structured-on treatment "structured report" "AGENT_STRUCTURED_REPORT_ENABLED=true"
fi
if selected adv; then
  add adv pii-guard-on treatment "PII guard on, ADV tasks only" "AGENT_PII_GUARD_ENABLED=true" \
    "--difficulty ADV"
fi
if selected cache; then
  # The control config again, at this commit (conversation caching in core/llm.py): compare
  # $/task and Cache hit with a --control from before that change.
  add cache sonnet-cache treatment "Sonnet, all features off, conversation cached" ""
fi
if selected replicate; then
  add replicate sonnet-replicate treatment "Sonnet, all features off (replicate)" ""
fi
if selected opus; then
  add opus opus treatment "Opus, all features off" "AGENT_MODEL=$OPUS"
fi
if selected hybrid-sweep; then
  for w in $HYBRID_WEIGHTS; do
    [[ $w =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]] || die "--hybrid-weights: '$w' is not in [0, 1]"
    add hybrid-sweep "hybrid-w$w" treatment "semantic layer, hybrid, weight $w" \
      "AGENT_SEMANTIC_LAYER_ENABLED=true AGENT_SEMANTIC_BACKEND=hybrid AGENT_SEMANTIC_HYBRID_WEIGHT=$w" \
      "--difficulty L2 --difficulty L3"
  done
fi

arm_env() {  # $1 = overrides; prints BASE_ENV with the overrides applied, one per line
  local base kv out
  for base in "${BASE_ENV[@]}"; do
    out=$base
    for kv in $1; do [[ ${kv%%=*} == "${base%%=*}" ]] && out=$kv; done
    printf '%s\n' "$out"
  done
}

flag_for() {  # eval run's explicit flags, matching the env (recorded in meta.json)
  local overrides=$1 flags=()
  if [[ " $overrides " == *" AGENT_ROUTING_ENABLED=true "* ]]; then flags+=(--routing); else flags+=(--no-routing); fi
  if [[ " $overrides " == *" AGENT_SEMANTIC_LAYER_ENABLED=true "* ]]; then
    flags+=(--semantic-layer)
  else
    flags+=(--no-semantic-layer)
  fi
  printf '%s\n' "${flags[@]}"
}

LIMIT_ARGS=()
[[ -n $LIMIT ]] && LIMIT_ARGS=(--limit "$LIMIT")
TAG_ARGS=()
for t in ${TAGS[@]+"${TAGS[@]}"}; do TAG_ARGS+=(--tag "$t"); done
JS_ARGS=()
[[ $JUDGE_SAMPLES == 1 ]] || JS_ARGS=(--judge-samples "$JUDGE_SAMPLES")

estimate_cap() {  # $1 = overrides, $2 = task selection
  if [[ -n $FIXED_BUDGET ]]; then echo "$FIXED_BUDGET"; return; fi
  local env_lines tasks=()
  lines_into env_lines < <(arm_env "$1")
  [[ -n ${2:-} ]] && read -r -a tasks <<< "$2"
  env "${env_lines[@]}" "${PY[@]}" -m analyst_agent.eval.experiments estimate \
    --format usd --factor "$CAP_FACTOR" ${tasks[@]+"${tasks[@]}"} \
    ${TAG_ARGS[@]+"${TAG_ARGS[@]}"} ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"} \
    ${JS_ARGS[@]+"${JS_ARGS[@]}"}
}

latest_run() { ls -1d "$1"/*/ 2>/dev/null | sort | tail -n 1 | sed 's:/$::'; }
resumable_run() {  # $1 = arm -> the arm's latest run in $OUT when --resume and it has meta.json
  local run
  [[ $RESUME == 1 ]] || return 0
  run=$(latest_run "$OUT/$1")
  [[ -n $run && -f $run/meta.json ]] && echo "$run"
  return 0
}

eval_cmd() {  # $1 = arm, $2 = overrides, $3 = cap, $4 = task selection -> one arg per line
  local flags prev tasks=()
  prev=$(resumable_run "$1")
  if [[ -n $prev ]]; then  # task list, agent, judge, flags and timeout come from its meta.json
    printf '%s\n' "${PY[@]}" -m analyst_agent.eval run --resume "$prev" \
      --concurrency "$CONCURRENCY" --budget-usd "$3" ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"}
    return
  fi
  lines_into flags < <(flag_for "$2")
  [[ -n ${4:-} ]] && read -r -a tasks <<< "$4"
  printf '%s\n' "${PY[@]}" -m analyst_agent.eval run --agent "$AGENT" \
    --judge-model "$JUDGE" --concurrency "$CONCURRENCY" --timeout "$TIMEOUT" \
    --budget-usd "$3" "${flags[@]}" ${tasks[@]+"${tasks[@]}"} ${TAG_ARGS[@]+"${TAG_ARGS[@]}"} \
    ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"} \
    ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"} ${JS_ARGS[@]+"${JS_ARGS[@]}"} --runs-dir "$OUT/$1"
}

# ---- pre-flight
if [[ $AGENT == core ]]; then
  [[ -n ${ANTHROPIC_API_KEY:-} ]] || die "ANTHROPIC_API_KEY is not set: --agent core needs it \
(and the L3 judge would be skipped). Use --agent dry-run for a free check."
  if { selected semantic || selected hybrid-sweep; } \
    && ! "${PY[@]}" -c "import sentence_transformers" 2>/dev/null; then
    die "the embedding / hybrid arms need the optional extra: uv sync --extra embeddings"
  fi
elif { selected semantic || selected hybrid-sweep; } && ! "${PY[@]}" -c "import sentence_transformers" 2>/dev/null; then
  echo "warning: sentence-transformers is not installed; in this dry run the embedding/hybrid" \
    "arms record a retrieval error and continue without definitions" >&2
fi

TAG_NOTE=""
[[ ${#TAGS[@]} -gt 0 ]] && TAG_NOTE=" tagged ${TAGS[*]}"
echo "Plan ($AGENT agent, ${LIMIT:-all} tasks$TAG_NOTE, judge $JUDGE${BATCH_ARGS:+ batched} x$JUDGE_SAMPLES, out $OUT):"
CAPS=()
TOTAL_CAP=0
for spec in "${ARMS[@]}"; do
  IFS='|' read -r exp arm role label overrides tasks <<< "$spec"
  cap=$(estimate_cap "$overrides" "$tasks")
  CAPS+=("$cap")
  TOTAL_CAP=$(awk -v a="$TOTAL_CAP" -v b="$cap" 'BEGIN { printf "%.2f", a + b }')
  prev=$(resumable_run "$arm")
  printf '  %-11s %-19s %-9s cap $%-8s %s%s\n' "$exp" "$arm" "$role" "$cap" "$label" \
    "${prev:+ (resume $prev)}"
done
[[ -n $CONTROL_DIR ]] && echo "  control: reusing $CONTROL_DIR"
MAX_TOTAL=${MAX_TOTAL:-$TOTAL_CAP}
echo "  sum of caps \$$TOTAL_CAP; stop starting arms at \$$MAX_TOTAL"

if [[ $PRINT_ONLY == 1 ]]; then
  for i in "${!ARMS[@]}"; do
    IFS='|' read -r exp arm role label overrides tasks <<< "${ARMS[$i]}"
    lines_into cmd < <(eval_cmd "$arm" "$overrides" "${CAPS[$i]}" "$tasks")
    echo
    echo "# $exp / $arm ($label)"
    printf '%s \\\n' "$(arm_env "$overrides" | tr '\n' ' ')"
    printf '  %s\n' "${cmd[*]}"
  done
  exit 0
fi

if [[ $AGENT == core && $YES != 1 ]]; then
  read -r -p "Spend up to \$$MAX_TOTAL on real API calls? [y/N] " ok
  [[ $ok == y || $ok == Y ]] || { echo "aborted"; exit 1; }
fi

# ---- run
mkdir -p "$OUT"
MANIFEST=$OUT/manifest.tsv
printf 'experiment\tarm\trole\trun_dir\tconfig\n' > "$MANIFEST"
SPENT=0
FAILED=()
CONTROL_RUN=$CONTROL_DIR

run_spend() {
  "${PY[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("spend_usd", 0))' \
    "$1/meta.json"
}
not_started() {  # tasks the arm's --budget-usd cap kept from starting
  "${PY[@]}" -c 'import json,sys
print((json.load(open(sys.argv[1])).get("budget") or {}).get("tasks_not_started", 0))' \
    "$1/meta.json"
}

for i in "${!ARMS[@]}"; do
  IFS='|' read -r exp arm role label overrides tasks <<< "${ARMS[$i]}"
  if awk -v s="$SPENT" -v m="$MAX_TOTAL" 'BEGIN { exit !(s > 0 && s >= m) }'; then
    echo "== skip $exp/$arm: total spend \$$SPENT reached --max-total-usd \$$MAX_TOTAL" >&2
    FAILED+=("$exp/$arm (not started: total budget)")
    continue
  fi
  echo
  echo "== $exp / $arm ($label), cap \$${CAPS[$i]}"
  lines_into env_lines < <(arm_env "$overrides")
  lines_into cmd < <(eval_cmd "$arm" "$overrides" "${CAPS[$i]}" "$tasks")
  mkdir -p "$OUT/$arm"
  rc=0
  prev=$(resumable_run "$arm")
  before=0
  [[ -n $prev ]] && before=$(run_spend "$prev")
  env "${env_lines[@]}" "${cmd[@]}" >> "$OUT/$arm.log" 2>&1 || rc=$?
  [[ $rc == 0 ]] || FAILED+=("$exp/$arm (exit $rc; see $OUT/$arm.log)")
  grep -E '^\| (Accuracy \(scored\)|Not started|Errors / timeouts|Total cost) ' "$OUT/$arm.log" \
    | sed 's/^/   /' || true
  run=$(latest_run "$OUT/$arm")
  if [[ -z $run || ! -f $run/results.jsonl ]]; then
    FAILED+=("$exp/$arm (no results)")
    continue
  fi
  spend=$(awk -v a="$(run_spend "$run")" -v b="$before" 'BEGIN { printf "%.4f", a - b }')
  SPENT=$(awk -v a="$SPENT" -v b="$spend" 'BEGIN { printf "%.4f", a + b }')
  echo "   -> $run (spent \$$spend, total \$$SPENT)"
  skipped=$(not_started "$run")
  [[ $skipped == 0 ]] || FAILED+=("$exp/$arm (cap hit: $skipped tasks not started)")
  printf '%s\t%s\t%s\t%s\t%s\n' "$exp" "$arm" "$role" "$run" "$label" >> "$MANIFEST"
  [[ $exp == baseline && $arm == sonnet ]] && CONTROL_RUN=$run
done

# The shared control appears in each selected experiment's table.
if [[ -n $CONTROL_RUN ]]; then
  for e in critic semantic routing structured adv cache replicate opus hybrid-sweep; do
    selected "$e" || continue
    printf '%s\t%s\t%s\t%s\t%s\n' "$e" sonnet control "$CONTROL_RUN" "Sonnet, all features off" \
      >> "$MANIFEST"
  done
  if selected baseline && [[ -n $CONTROL_DIR ]]; then
    printf '%s\t%s\t%s\t%s\t%s\n' baseline sonnet control "$CONTROL_RUN" \
      "Sonnet, all features off" >> "$MANIFEST"
  fi
fi

echo
"${PY[@]}" -m analyst_agent.eval.experiments summary "$MANIFEST" --out "$SUMMARY" \
  --agent "$AGENT" > /dev/null
[[ $SUMMARY -ef $OUT/summary.md ]] || cp "$SUMMARY" "$OUT/summary.md"
echo "summary: $SUMMARY (copy in $OUT/summary.md); manifest: $MANIFEST; total spend \$$SPENT"
if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf 'incomplete arms:\n' >&2
  printf '  %s\n' "${FAILED[@]}" >&2
  exit 1
fi
