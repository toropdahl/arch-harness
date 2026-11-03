#!/usr/bin/env bash
# Context-load experiment on the GPU box (qwen3.5-397b on vLLM).
# Plan: notes/2026-10-25-context-load-plan.md. Config: configs/vllm_load.yaml.
#
#   bash shell_scripts/run_load_gpu.sh l2            # 3 arms @ 8000 tokens (decisive, ~11h)
#   bash shell_scripts/run_load_gpu.sh smoke-fanout  # 2 tasks, multi_fanout @ 8000 (~15 min)
#   bash shell_scripts/run_load_gpu.sh fanout        # multi_fanout @ 8000 (~5h; pairs with l2)
#   bash shell_scripts/run_load_gpu.sh l3            # single + multi + fanout @ 16000 (~18h)
#   bash shell_scripts/run_load_gpu.sh fanout-l0     # multi_fanout @ 0 (~3h; fanout DiD baseline)
#   bash shell_scripts/run_load_gpu.sh l0            # single_compact @ 0 (~1.5h)
#   bash shell_scripts/run_load_gpu.sh l1            # 3 arms @ 2000 tokens (~8h)
#   bash shell_scripts/run_load_gpu.sh l0-baselines  # re-run single + multi @ 0 (~4.7h, optional)
#   bash shell_scripts/run_load_gpu.sh smoke         # 2 tasks x 3 arms @ 8000 (~20 min)
#   bash shell_scripts/run_load_gpu.sh smoke-handoff # 2 tasks, multi_handoff @ 8000
#   bash shell_scripts/run_load_gpu.sh handoff-all   # multi_handoff @ 0, 8000, 16000
#
# Several phases run one after another:  run_load_gpu.sh l2 l3
# --shutdown stops the vLLM container when the script exits -- after the last
# phase, or earlier if a phase fails or is interrupted -- so the GPUs are not
# held when nobody is around:  run_load_gpu.sh --shutdown l2 l3
# --until=HH:MM stops at that clock time (the next one, if it has passed today):
# the running sweep gets SIGINT, as from Ctrl-C, remaining phases are skipped,
# and with --shutdown vLLM is then stopped. Episodes in flight are lost and
# re-run on resume. Splits a long schedule over several nights:
#   run_load_gpu.sh --shutdown --until=09:50 fanout l3   # night 1
#   run_load_gpu.sh --shutdown --until=09:50 l3          # night 2 resumes
#
# Every phase resumes: tasks already in an arm's episodes.jsonl are skipped, so
# a stopped run restarts where it was (episodes in flight when it stopped are
# re-run). A finished arm is skipped entirely.
#
# Long phases: run inside tmux so an ssh drop does not kill them:
#   tmux new -s load                                # then, inside it:
#   bash shell_scripts/run_load_gpu.sh --shutdown l2
#   detach: Ctrl-b d    reattach: tmux attach -t load
# Output is also tee'd to logs/gpu_load_<phase>_<time>.log.
#
# Do not git pull while this is running: bash reads the script as it runs, so
# changing it underneath a live run can execute garbage.
#
# Every run is named load_test_langgraph_<arm>[_pad<N>], so nothing appends to
# an existing results dir. Copy results/load_*/ back afterwards -- the
# episodes.jsonl files, not just the logs.
set -euo pipefail

VLLM_CONTAINER="${VLLM_CONTAINER:-vllm}"   # vLLM runs in Docker on vs-c1
SHUTDOWN=0
UNTIL=""
PHASES=()
for a in "$@"; do
  case "$a" in
    --shutdown) SHUTDOWN=1 ;;
    --until=*) UNTIL="${a#--until=}" ;;
    *) PHASES+=("$a") ;;
  esac
done
cd "$(dirname "$0")/.."
# Another model: CONFIG=configs/vllm_small.yaml PREFIX_TAG=small_
# VLLM_CONTAINER=vllm-35b. PREFIX_TAG keeps its results out of the 397B
# dirs -- without it --resume would skip tasks the 397B already ran.
CONFIG="${CONFIG:-configs/vllm_load.yaml}"
PREFIX_TAG="${PREFIX_TAG:-}"

usage() { sed -n '2,43p' "$0"; exit 2; }
[ ${#PHASES[@]} -gt 0 ] || usage

# phase -> ARMS LEVELS EXTRA PREFIX; validated up front so a typo in the last
# phase does not surface hours in
phase_spec() {
  EXTRA=""; PREFIX=load_
  case "$1" in
    l2)           ARMS="single multi_homogeneous single_compact"; LEVELS="8000" ;;
    fanout)       ARMS="multi_fanout";                            LEVELS="8000" ;;
    fanout-l0)    ARMS="multi_fanout";                            LEVELS="0" ;;
    l3)           ARMS="multi_fanout multi_homogeneous single";   LEVELS="16000" ;;
    l1)           ARMS="single multi_homogeneous single_compact"; LEVELS="2000" ;;
    l0)           ARMS="single_compact";                          LEVELS="0" ;;
    l0-baselines) ARMS="single multi_homogeneous";                LEVELS="0" ;;
    smoke)        ARMS="single multi_homogeneous single_compact"; LEVELS="8000"
                  EXTRA="--tasks 2"; PREFIX=smoke_load_ ;;
    smoke-fanout) ARMS="multi_fanout";                            LEVELS="8000"
                  EXTRA="--tasks 2"; PREFIX=smoke_load_ ;;
    handoff-all)  ARMS="multi_handoff";                     LEVELS="0 8000 16000" ;;
    smoke-handoff) ARMS="multi_handoff";                          LEVELS="8000"
                  EXTRA="--tasks 2"; PREFIX=smoke_load_ ;;
    *) return 1 ;;
  esac
}
for phase in "${PHASES[@]}"; do
  phase_spec "$phase" || { echo "unknown phase: $phase"; usage; }
done

DEADLINE=""
if [ -n "$UNTIL" ]; then
  DEADLINE=$(date -d "$UNTIL" +%s 2>/dev/null) \
    || { echo "--until: cannot parse '$UNTIL' (want HH:MM; needs GNU date)"; exit 2; }
  [ "$DEADLINE" -gt "$(date +%s)" ] || DEADLINE=$((DEADLINE + 86400))
  echo "deadline: $(date -d "@$DEADLINE")"
fi

stop_vllm() {
  echo
  echo "[$(date)] --shutdown: stopping container $VLLM_CONTAINER"
  docker stop "$VLLM_CONTAINER" && echo "[$(date)] vLLM stopped" \
    || echo "[$(date)] docker stop $VLLM_CONTAINER FAILED -- stop it by hand"
}
# EXIT covers success, a failed phase (set -e) and Ctrl-C alike
if [ "$SHUTDOWN" = 1 ]; then trap stop_vllm EXIT; fi
if [ "$SHUTDOWN" = 1 ] && ! docker inspect "$VLLM_CONTAINER" >/dev/null 2>&1; then
  echo "--shutdown: no docker container named $VLLM_CONTAINER (set VLLM_CONTAINER)"
  trap - EXIT; exit 1
fi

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
HIT_DEADLINE=0
for phase in "${PHASES[@]}"; do
  phase_spec "$phase"
  PREFIX="${PREFIX_TAG}${PREFIX}"
  LOG="logs/gpu_load_${PREFIX_TAG}${phase}_$(date +%Y%m%dT%H%M%S).log"
  echo "phase=$phase arms=[$ARMS] levels=[$LEVELS] prefix=$PREFIX -> $LOG"

  RUN=(python3 scripts/sweep.py "$CONFIG" --arms $ARMS --pad-tokens $LEVELS
       --name-prefix "$PREFIX" --resume $EXTRA)
  if [ -n "$DEADLINE" ]; then
    left=$(( DEADLINE - $(date +%s) ))
    if [ "$left" -le 0 ]; then
      echo "[$(date)] deadline reached; not starting $phase"; HIT_DEADLINE=1; break
    fi
    # --foreground keeps the sweep in the terminal's process group, so Ctrl-C
    # still reaches it (without it, timeout moves the sweep into its own group
    # and Ctrl-C did nothing). At the deadline only sweep.py gets the SIGINT;
    # its subprocess.run then kills the running run.py, which loses only the
    # episodes in flight. KILL two minutes later if anything ignores it.
    RUN=(timeout --foreground -s INT -k 120 "$left" "${RUN[@]}")
  fi
  rc=0
  "${RUN[@]}" 2>&1 | tee "$LOG" || rc=$?
  if [ -n "$DEADLINE" ] && { [ "$rc" = 124 ] || [ "$rc" = 137 ]; }; then
    echo "[$(date)] deadline reached during $phase; rerun the same command to resume"
    HIT_DEADLINE=1; break
  fi
  [ "$rc" = 0 ] || exit "$rc"

  echo
  echo "done: $phase. Leader-peak lines (H2 manipulation check):"
  grep "leader peak" "$LOG" || true
  echo
done

# exit 3 when the deadline cut the schedule short, so a second command chained
# with && does not start -- it would read --until=09:50 as TOMORROW's 09:50
[ "$HIT_DEADLINE" = 0 ] || exit 3

echo "analyse (once l2 is done, with the Oct 25 runs as L0):"
echo "  python3 scripts/tools/analyze_load.py results/test_langgraph_single \\"
echo "      results/test_langgraph_multi_homogeneous results/load_test_langgraph_* \\"
echo "      --out notes/figures/load-qwen --json notes/figures/load-qwen/stats.json"
