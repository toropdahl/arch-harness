#!/usr/bin/env bash
# One night of runs on qwen3.5-35b-a3b with the 4-GPU vLLM container. Plans:
#   handoff (default; notes/2026-11-04-handoff-arm.md)
#     1. trials 2 and 3 at padding 0, single + multi_handoff, ~2.5 h --
#        first, so they can be analysed while the rest runs
#     2. multi_handoff at padding 8000, trial 1, ~1.2 h
#   l3 (notes/2026-11-03-small-model-preregistration.md, S3/S4)
#     1. single at 16000, trial 1 -- the primary test, so it runs first
#     2. multi_homogeneous at 16000, trial 1 (resumes where it stopped)
#     3. multi_handoff at 16000, trial 1 (exploratory), if time is left
#
# Usage, inside tmux:
#   tmux new -s night
#   bash shell_scripts/run_handoff_night.sh            # handoff plan, stops at 09:50
#   bash shell_scripts/run_handoff_night.sh --plan=l3 --until=08:00
#   detach: Ctrl-b d    reattach: tmux attach -t night
#
# Starts the vLLM container, waits until it serves the model, and stops it
# when the script exits for any reason (done, deadline, failure, Ctrl-C).
# Every run resumes: rerun the same command to continue after a stop.
# VLLM_CONTAINER picks the container (default: the 4-GPU one, since GPU 0 is
# shared with another user). Output is tee'd to logs/handoff_night_<time>.log.
#
# Do not git pull while this is running: bash reads the script as it runs.
set -euo pipefail

VLLM_CONTAINER="${VLLM_CONTAINER:-vllm-35b-4gpu}"
CONFIG=configs/vllm_small.yaml
MODEL=qwen3.5-35b-a3b
UNTIL=09:50
PLAN=handoff
for a in "$@"; do
  case "$a" in
    --until=*) UNTIL="${a#--until=}" ;;
    --plan=*) PLAN="${a#--plan=}" ;;
    *) sed -n '2,25p' "$0"; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."

DEADLINE=$(date -d "$UNTIL" +%s 2>/dev/null) \
  || { echo "--until: cannot parse '$UNTIL' (want HH:MM; needs GNU date)"; exit 2; }
[ "$DEADLINE" -gt "$(date +%s)" ] || DEADLINE=$((DEADLINE + 86400))
echo "deadline: $(date -d "@$DEADLINE")"

# the user simulator (gpt-4o) needs the OpenAI key
if [ -f .env ]; then set -a; . ./.env; set +a; fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "OPENAI_API_KEY is not set (needed by the gpt-4o user simulator)"; exit 1
fi

stop_vllm() {
  echo
  echo "[$(date)] stopping container $VLLM_CONTAINER"
  docker stop "$VLLM_CONTAINER" >/dev/null && echo "[$(date)] vLLM stopped" \
    || echo "[$(date)] docker stop $VLLM_CONTAINER FAILED -- stop it by hand"
}
trap stop_vllm EXIT

echo "[$(date)] starting $VLLM_CONTAINER"
docker start "$VLLM_CONTAINER" >/dev/null
until curl -s localhost:8000/v1/models | grep -q "$MODEL"; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$VLLM_CONTAINER")" != true ]; then
    echo "$VLLM_CONTAINER exited during startup; see: docker logs $VLLM_CONTAINER"
    exit 1
  fi
  sleep 10
done
echo "[$(date)] vLLM serving $MODEL"

export PYTHONUNBUFFERED=1
mkdir -p logs
LOG="logs/handoff_night_$(date +%Y%m%dT%H%M%S).log"
echo "log: $LOG"

# each step: name, then the sweep arguments
case "$PLAN" in
  handoff) steps=(
    "t2 pad0|--arms single multi_handoff --pad-tokens 0 --name-prefix small_t2_load_"
    "t3 pad0|--arms single multi_handoff --pad-tokens 0 --name-prefix small_t3_load_"
    "t1 pad8000|--arms multi_handoff --pad-tokens 8000 --name-prefix small_load_"
  ) ;;
  l3) steps=(
    "single pad16000|--arms single --pad-tokens 16000 --name-prefix small_load_"
    "multi pad16000|--arms multi_homogeneous --pad-tokens 16000 --name-prefix small_load_"
    "handoff pad16000|--arms multi_handoff --pad-tokens 16000 --name-prefix small_load_"
  ) ;;
  *) echo "unknown plan: $PLAN (handoff | l3)"; exit 2 ;;
esac
for step in "${steps[@]}"; do
  name="${step%%|*}"; args="${step#*|}"
  left=$(( DEADLINE - $(date +%s) ))
  if [ "$left" -le 0 ]; then
    echo "[$(date)] deadline reached; not starting $name"; break
  fi
  echo "[$(date)] step $name: $args"
  rc=0
  # --foreground keeps Ctrl-C working; at the deadline the sweep gets SIGINT
  # and loses only the episodes in flight (see run_load_gpu.sh)
  timeout --foreground -s INT -k 120 "$left" \
    python3 scripts/sweep.py "$CONFIG" $args --resume 2>&1 | tee -a "$LOG" || rc=$?
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    echo "[$(date)] deadline reached during $name; rerun to resume"; break
  fi
  [ "$rc" = 0 ] || exit "$rc"
  echo "[$(date)] done: $name"
done
