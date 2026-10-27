#!/usr/bin/env bash
# Context-load experiment on the GPU box (qwen3.5-397b on vLLM).
# Plan: notes/2026-10-25-context-load-plan.md. Config: configs/vllm_load.yaml.
#
#   bash shell_scripts/run_load_gpu.sh l2            # 3 arms @ 8000 tokens (decisive, ~11h)
#   bash shell_scripts/run_load_gpu.sh l0            # single_compact @ 0 (~1.5h)
#   bash shell_scripts/run_load_gpu.sh l1            # 3 arms @ 2000 tokens (~8h)
#   bash shell_scripts/run_load_gpu.sh l0-baselines  # re-run single + multi @ 0 (~4.7h, optional)
#   bash shell_scripts/run_load_gpu.sh smoke         # 2 tasks x 3 arms @ 8000 (~20 min)
#
# Long phases: run inside tmux so an ssh drop does not kill them:
#   tmux new -s load                                # then, inside it:
#   bash shell_scripts/run_load_gpu.sh l2
#   detach: Ctrl-b d    reattach: tmux attach -t load
# Output is also tee'd to logs/gpu_load_<phase>_<time>.log.
#
# Every run is named load_test_langgraph_<arm>[_pad<N>], so nothing appends to
# an existing results dir. Copy results/load_*/ back afterwards -- the
# episodes.jsonl files, not just the logs.
set -euo pipefail

phase="${1:-}"
cd "$(dirname "$0")/.."
CONFIG=configs/vllm_load.yaml
PREFIX=load_

case "$phase" in
  l2)           ARMS="single multi_homogeneous single_compact"; LEVELS="8000"; EXTRA="" ;;
  l1)           ARMS="single multi_homogeneous single_compact"; LEVELS="2000"; EXTRA="" ;;
  l0)           ARMS="single_compact";                          LEVELS="0";    EXTRA="" ;;
  l0-baselines) ARMS="single multi_homogeneous";                LEVELS="0";    EXTRA="" ;;
  smoke)        ARMS="single multi_homogeneous single_compact"; LEVELS="8000"
                EXTRA="--tasks 2"; PREFIX=smoke_load_ ;;
  *) sed -n '2,19p' "$0"; exit 2 ;;
esac

# Python buffers stdout when it is redirected to a file, which left an earlier
# run's log silent for its whole duration. Unbuffered, the log is live.
export PYTHONUNBUFFERED=1

# the user simulator (gpt-4o) needs the OpenAI key; litellm also reads .env
if [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "OPENAI_API_KEY is not set (needed by the gpt-4o user simulator)"; exit 1
fi

# vLLM must be up and serving the configured model; report its context window
python3 - "$CONFIG" <<'EOF'
import json, sys, urllib.request
sys.path.insert(0, "src")
from harness.config import load_config
cfg = load_config(sys.argv[1])
spec = cfg.models["agent"]
url = spec.base_url.rstrip("/") + "/models"
try:
    data = json.load(urllib.request.urlopen(url, timeout=10))["data"]
except Exception as exc:
    sys.exit(f"vLLM not reachable at {url}: {exc}")
match = [m for m in data if m.get("id") == spec.name]
if not match:
    sys.exit(f"{url} does not serve {spec.name!r}; it serves {[m.get('id') for m in data]}")
mml = match[0].get("max_model_len")
print(f"vLLM ok: {spec.name}, max_model_len={mml}")
if mml and mml < 160_000:
    print(f"  note: at pad 8000 a few single-agent episodes may exceed {mml} tokens;"
          f" they will be labelled context_overflow")
EOF

mkdir -p logs
LOG="logs/gpu_load_${phase}_$(date +%Y%m%dT%H%M%S).log"
echo "phase=$phase arms=[$ARMS] levels=[$LEVELS] prefix=$PREFIX -> $LOG"

python3 scripts/sweep.py "$CONFIG" --arms $ARMS --pad-tokens $LEVELS \
    --name-prefix "$PREFIX" $EXTRA 2>&1 | tee "$LOG"

echo
echo "done: $phase. Leader-peak lines (H2 manipulation check):"
grep "leader peak" "$LOG" || true
echo
echo "analyse (once l2 is done, with the Oct 25 runs as L0):"
echo "  python3 scripts/tools/analyze_load.py results/test_langgraph_single \\"
echo "      results/test_langgraph_multi_homogeneous results/load_test_langgraph_* \\"
echo "      --out notes/figures/load-qwen --json notes/figures/load-qwen/stats.json"
