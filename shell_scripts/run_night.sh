#!/usr/bin/env bash
# Run a plan file on the GPU box: start the vLLM container, run each step of
# the plan as one scripts/sweep.py call (always with --resume), and stop the
# container when the script exits for any reason.
#
#   bash shell_scripts/run_night.sh shell_scripts/plans/example.txt --until=09:00
#   bash shell_scripts/run_night.sh <plan> --for=90 --step-max=75
#
# A plan file has one step per line: a short name, '|', then the arguments
# for scripts/sweep.py, config first. Blank lines and lines starting with #
# are ignored:
#
#   t1 single|configs/vllm_small_localuser.yaml --arms single --pad-tokens 0 --name-prefix thesis_t1_
#
# Options:
#   --until=HH:MM   stop at that clock time (the next one, if it has passed
#                   today; default 09:50). The running sweep gets SIGINT and
#                   loses only the episodes in flight.
#   --for=MIN       stop after MIN minutes instead.
#   --step-max=MIN  stop a single step after MIN minutes and go on to the
#                   next. The agent model has no max_tokens, so a runaway
#                   generation can hold the last episode of a run for hours;
#                   without a cap one stalled step eats the rest of the night.
#
# Rerunning the same command resumes: every step skips the episodes it
# already has, so only what a deadline or a step cap cut off runs again.
#
# Environment: VLLM_CONTAINER (default vllm-35b-4gpu-b, GPUs 2,3,5,6; GPU 0
# belongs to someone else), MODEL (default qwen3.5-35b-a3b), KEEP_VLLM=1 to
# leave the container running. A step whose config has no user_base_url uses
# the gpt-4o user simulator and needs OPENAI_API_KEY (read from .env).
#
# Run it inside tmux (tmux new -s night; detach with Ctrl-b d). Do not
# git pull while it runs: bash reads the script as it goes.
set -euo pipefail

VLLM_CONTAINER="${VLLM_CONTAINER:-vllm-35b-4gpu-b}"
MODEL="${MODEL:-qwen3.5-35b-a3b}"
PLAN_FILE=
UNTIL=
FOR=
STEP_MAX=
for a in "$@"; do
  case "$a" in
    --until=*) UNTIL="${a#--until=}" ;;
    --for=*) FOR="${a#--for=}" ;;
    --step-max=*) STEP_MAX="${a#--step-max=}" ;;
    -*) sed -n '2,34p' "$0"; exit 2 ;;
    *) PLAN_FILE="$a" ;;
  esac
done
[ -n "$PLAN_FILE" ] || { sed -n '2,34p' "$0"; exit 2; }
[ -f "$PLAN_FILE" ] || { echo "no such plan file: $PLAN_FILE"; exit 2; }
PLAN_FILE="$(cd "$(dirname "$PLAN_FILE")" && pwd)/$(basename "$PLAN_FILE")"
for v in "$FOR" "$STEP_MAX"; do
  case "$v" in ""|*[!0-9]*) [ -z "$v" ] || { echo "want whole minutes, got '$v'"; exit 2; } ;; esac
done
cd "$(dirname "$0")/.."

steps=()
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in ""|\#*) continue ;; esac
  case "$line" in *"|"*) ;; *) echo "plan line without '|': $line"; exit 2 ;; esac
  steps+=("$line")
done < "$PLAN_FILE"
[ "${#steps[@]}" -gt 0 ] || { echo "no steps in $PLAN_FILE"; exit 2; }

[ -n "$UNTIL" ] || [ -n "$FOR" ] || UNTIL=09:50
if [ -n "$FOR" ]; then
  DEADLINE=$(( $(date +%s) + FOR * 60 ))
else
  DEADLINE=$(date -d "$UNTIL" +%s 2>/dev/null) \
    || { echo "--until: cannot parse '$UNTIL' (want HH:MM; needs GNU date)"; exit 2; }
  [ "$DEADLINE" -gt "$(date +%s)" ] || DEADLINE=$((DEADLINE + 86400))
fi

# the gpt-4o user simulator needs the OpenAI key; the GPU one does not
if [ -f .env ]; then set -a; . ./.env; set +a; fi
for step in "${steps[@]}"; do
  args="${step#*|}"; config="${args%% *}"
  [ -f "$config" ] || { echo "step '${step%%|*}': no such config: $config"; exit 2; }
  if ! grep -q '^user_base_url:' "$config" && [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "OPENAI_API_KEY is not set; $config uses the gpt-4o user simulator"; exit 1
  fi
done

export PYTHONUNBUFFERED=1
mkdir -p logs
LOG="logs/night_$(date +%Y%m%dT%H%M%S).log"
{ echo "plan: $PLAN_FILE (${#steps[@]} steps)"
  echo "deadline: $(date -d "@$DEADLINE")${STEP_MAX:+, step cap $STEP_MAX min}"
  echo "log: $LOG"; } | tee -a "$LOG"

stop_vllm() {
  echo
  echo "[$(date)] stopping container $VLLM_CONTAINER"
  docker stop "$VLLM_CONTAINER" >/dev/null && echo "[$(date)] vLLM stopped" \
    || echo "[$(date)] docker stop $VLLM_CONTAINER FAILED -- stop it by hand"
}
[ "${KEEP_VLLM:-0}" = 1 ] || trap stop_vllm EXIT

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

for step in "${steps[@]}"; do
  name="${step%%|*}"; args="${step#*|}"
  left=$(( DEADLINE - $(date +%s) ))
  if [ "$left" -le 0 ]; then
    echo "[$(date)] deadline reached; not starting $name" | tee -a "$LOG"; break
  fi
  limit=$left; capped=0
  if [ -n "$STEP_MAX" ] && [ $(( STEP_MAX * 60 )) -lt "$left" ]; then
    limit=$(( STEP_MAX * 60 )); capped=1
  fi
  echo "[$(date)] step $name: $args" | tee -a "$LOG"
  rc=0
  # --foreground keeps Ctrl-C working; at the deadline or the step cap the
  # sweep gets SIGINT and loses only the episodes in flight
  # shellcheck disable=SC2086  # args is a list of sweep.py arguments
  timeout --foreground -s INT -k 120 "$limit" \
    python3 scripts/sweep.py $args --resume 2>&1 | tee -a "$LOG" || rc=$?
  if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
    if [ "$capped" = 1 ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
      echo "[$(date)] step cap of $STEP_MAX min reached during $name; moving on (a rerun resumes it)" | tee -a "$LOG"
      continue
    fi
    echo "[$(date)] deadline reached during $name; rerun to resume" | tee -a "$LOG"; break
  fi
  [ "$rc" = 0 ] || exit "$rc"
  echo "[$(date)] done: $name" | tee -a "$LOG"
done
