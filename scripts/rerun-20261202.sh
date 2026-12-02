#!/usr/bin/env zsh
# Follow-up runs of 2026-12-02, against the published control
# (runs/experiments/rerun-20261119/sonnet/20261120T021738Z/rescored):
#
#   (a) variance: one more run of the control config (--only replicate, cap $7), then
#       `eval variance` over the 3 control runs (2026-11-19, the 2026-12-02 cache run, this one)
#       -> docs/results/2026-12-02-variance.md.
#   (b) opus: Opus 5.5 as the agent, all features off, all 80 tasks (--only opus, cap $15).
#   (c) hybrid-sweep: the hybrid semantic layer at AGENT_SEMANTIC_HYBRID_WEIGHT 0.2, 0.35, 0.65
#       and 0.8 on the 40 L2 + L3 tasks (--only hybrid-sweep, cap $4 per arm).
#
# Every run: --judge-samples 3 --batch, like the control. First a preflight (<$0.01): key
# accepted, every model answers, embeddings extra installed; nothing is spent if it fails.
#
#   scripts/rerun-20261202.sh             # asks for the API key (not echoed), then runs it all
#   scripts/rerun-20261202.sh --dry-run   # free: dry-run agent on 8 tasks per arm, no key,
#                                         # writes under runs/experiments/rerun-20261202-dry-run
#
# Expected spend (real 2026-11/12 runs, 0.85x for caching): about $3.9 + $7.5 + 4 x $3.3 = $25;
# the caps add up to $38. Writes runs/experiments/{variance,opus,hybrid-sweep}-20261202/ (each
# with summary.md and manifest.tsv) and docs/results/2026-12-02-variance.md; commits nothing.
# Environment: CONTROL, CACHE_RUN, PYTHON (default "uv run python"), NO_CAFFEINATE=1.
emulate -L zsh
setopt err_exit no_unset pipe_fail

DRY_RUN=0
case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  "") ;;
  *) print -u2 "usage: $0 [--dry-run]"; exit 2 ;;
esac

cd "${0:A:h}/.."

# Keep the Mac awake for the whole run; the inner run_experiments.sh calls then skip their own.
if [[ $DRY_RUN == 0 && $(uname -s) == Darwin && -z ${RERUN_CAFFEINATED:-} && -z ${NO_CAFFEINATE:-} ]] \
  && (( $+commands[caffeinate] )); then
  RERUN_CAFFEINATED=1 exec caffeinate -i zsh "$0" "$@"
fi

CONTROL=${CONTROL:-runs/experiments/rerun-20261119/sonnet/20261120T021738Z/rescored}
CACHE_RUN=${CACHE_RUN:-runs/experiments/cache-20261202/sonnet-cache/20261202T075401Z}
PY=(${=PYTHON:-uv run python})
if (( DRY_RUN )); then
  BASE=runs/experiments/rerun-20261202-dry-run
  AGENT_ARGS=(--agent dry-run --limit 8 --yes)
  PREFLIGHT_ARGS=(--dry-run)
  VARIANCE_OUT=$BASE/variance.md
else
  BASE=runs/experiments
  AGENT_ARGS=(--agent core --yes)
  PREFLIGHT_ARGS=(--embeddings)
  VARIANCE_OUT=docs/results/2026-12-02-variance.md
fi
V=$BASE/variance-20261202
O=$BASE/opus-20261202
H=$BASE/hybrid-sweep-20261202
COMMON=(--control "$CONTROL" --judge-samples 3 --batch)

for f in "$CONTROL/results.jsonl" "$CACHE_RUN/results.jsonl"; do
  [[ -e $f ]] || { print -u2 "error: $f not found"; exit 2; }
done
for d in $V $O $H; do
  [[ ! -e $d/manifest.tsv ]] || { print -u2 "error: $d already holds a finished run"; exit 2; }
done

K=""
if (( ! DRY_RUN )); then
  if [[ ! -t 0 ]]; then  # e.g. Claude Code's `!` prefix: read would get EOF and exit silently
    print -u2 "error: no terminal to read the API key from; run this in your own terminal"
    exit 2
  fi
  read -rs "K?Anthropic API key (not echoed): " || { print; print -u2 "error: no key"; exit 2; }
  print
  [[ -n $K ]] || { print -u2 "error: empty key"; exit 2; }
fi
trap 'K=""' EXIT

FAILED=()
# with_key CMD...: the key goes to this one command's environment; nothing is exported.
with_key() { ANTHROPIC_API_KEY=$K RUN_EXPERIMENTS_CAFFEINATED=1 "$@"; }
latest_run() { local runs=($1/*(N/on)); (( $#runs )) && print -r -- ${runs[-1]}; }

print "git $(git rev-parse --short HEAD)$( [[ -z $(git status --porcelain) ]] || print ' (dirty)')"

# Preflight: a rejected key or a missing model stops everything before any money is spent.
print "\n== preflight"
mkdir -p $BASE
with_key $PY -m analyst_agent.eval.preflight --batch $PREFLIGHT_ARGS > $BASE/preflight-20261202.log 2>&1 || {
  grep -E 'FAIL|✗|error' $BASE/preflight-20261202.log | head -n 10 >&2 || true
  print -u2 "preflight failed (see $BASE/preflight-20261202.log); nothing was run"
  exit 1
}

# (a) Control replicate, then the noise of the three control runs.
print "\n== (a) control replicate (cap \$7)"
with_key scripts/run_experiments.sh $AGENT_ARGS $COMMON --only replicate --budget-usd 7 \
  --out $V --summary $V/summary.md || FAILED+=("replicate (see $V/sonnet-replicate.log)")
REP=$(latest_run $V/sonnet-replicate || true)
if [[ -n $REP && -f $REP/results.jsonl ]]; then
  print "\n== eval variance -> $VARIANCE_OUT"
  ANTHROPIC_API_KEY= $PY -m analyst_agent.eval variance $CONTROL $CACHE_RUN $REP \
    --title "Run-to-run variance of the Sonnet control (3 runs)" --out $VARIANCE_OUT \
    | sed -n '/^| Level/,/^$/p' || FAILED+=("eval variance")
else
  FAILED+=("eval variance (no replicate run)")
fi

# (b) Opus baseline.
print "\n== (b) opus, all features off (cap \$15)"
with_key scripts/run_experiments.sh $AGENT_ARGS $COMMON --only opus --budget-usd 15 \
  --out $O --summary $O/summary.md || FAILED+=("opus (see $O/opus.log)")

# (c) Hybrid weight sweep, L2 + L3 only; $4 per arm (the 0.5 arm's 40 L2 + L3 tasks cost $3.57
#     in agent calls before caching).
print "\n== (c) hybrid weight sweep, L2 + L3 (cap \$4 per arm)"
with_key scripts/run_experiments.sh $AGENT_ARGS $COMMON --only hybrid-sweep --budget-usd 4 \
  --out $H --summary $H/summary.md || FAILED+=("hybrid sweep (see $H/*.log)")

print "\n== done"
for d in $V $O $H; do
  [[ -f $d/summary.md ]] && print "summary: $d/summary.md"
done
[[ -f $VARIANCE_OUT ]] && print "variance: $VARIANCE_OUT"
if (( $#FAILED )); then
  print -u2 "failed or incomplete steps:"
  printf '  %s\n' $FAILED >&2
  exit 1
fi
