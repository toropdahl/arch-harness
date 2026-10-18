#!/usr/bin/env bash
# Find the concurrency that maximises throughput on this GPU.
#
#   ./shell_scripts/probe_concurrency.sh configs/vllm_dev.yaml 1 4 8
#   TASKS=8 ./shell_scripts/probe_concurrency.sh configs/vllm_dev.yaml 1 4 8 12
#
# Measures EPISODES PER MINUTE, not seconds per episode. With vLLM's continuous
# batching, per-episode latency rises as concurrency rises while total
# throughput still improves -- so per-episode time is the wrong signal. Pick the
# highest concurrency that still improves throughput, then stop: past
# saturation you pay latency for nothing.
#
# Runs on the dev split so no test tasks are spent on tuning.
set -uo pipefail

CONFIG="${1:-}"; shift || true
LEVELS=("$@")
TASKS="${TASKS:-8}"

if [[ -z "$CONFIG" || ${#LEVELS[@]} -eq 0 ]]; then
    echo "usage: $0 <config.yaml> <concurrency> [concurrency ...]" >&2
    exit 2
fi
[[ -f "$CONFIG" ]] || { echo "no such config: $CONFIG" >&2; exit 2; }
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs

printf '%-12s %-9s %-11s %-14s %s\n' concurrency episodes "total(s)" "episodes/min" "mean wall/ep(s)"
for c in "${LEVELS[@]}"; do
    LOG="logs/probe_c${c}.log"
    START=$SECONDS
    python scripts/run.py "$CONFIG" \
        --framework langgraph --architecture single \
        --tasks "$TASKS" --trials 1 --concurrency "$c" \
        --run-name "probe_c${c}" >"$LOG" 2>&1
    RC=$?
    ELAPSED=$(( SECONDS - START ))
    if [[ $RC -ne 0 ]]; then
        printf '%-12s FAILED -- see %s\n' "$c" "$LOG"
        tail -3 "$LOG" | sed 's/^/    /'
        continue
    fi
    python - "$c" "$ELAPSED" "results/probe_c${c}/summary.json" <<'PY'
import json, sys
c, elapsed, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = json.load(open(path))
n = d["n_episodes"]
rl = d.get("n_rate_limited", 0)
print(f"{c:<12} {n:<9} {elapsed:<11} "
      f"{n/max(elapsed,1)*60:<14.2f} {d['mean_wall_time_s']:.1f}"
      + (f"   !! {rl} rate limited" if rl else ""))
PY
done
echo
echo "Pick the highest level that still raised episodes/min. If 'mean wall/ep'"
echo "jumps sharply with no throughput gain, you are past saturation."
echo "Watch for rate limits too: the gpt-4o user simulator can still hit them."
