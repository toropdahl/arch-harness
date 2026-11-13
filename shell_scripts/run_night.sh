#!/usr/bin/env bash
# Run a plan file on the GPU box: start the vLLM container, run each step of
# the plan as one scripts/sweep.py call (always with --resume), and stop the
# container when the script exits for any reason.
#
#   bash shell_scripts/run_night.sh shell_scripts/plans/thesis.txt --until=09:00
#   bash shell_scripts/run_night.sh <plan> --for=90 --step-max=240
#
# A plan file has one step per line: a short name, '|', then the arguments
# for scripts/sweep.py, config first. Blank lines and lines starting with #
# are ignored:
#
#   t1 single|configs/thesis_retail.yaml --arms single --pad-tokens 0 --name-prefix thesis_t1_
#
# Options:
#   --until=HH:MM   stop at that time; any `date -d` string works, e.g.
#                   --until="2026-11-16 09:00" (default 09:50). The running
#                   sweep gets SIGINT and loses only the episodes in flight.
#   --for=MIN       stop after MIN minutes instead.
#   --step-max=MIN  stop a single step after MIN minutes and go on to the
#                   next: a backstop against an episode that hangs.
#
# Rerunning the same command resumes: every step skips the episodes it
# already has, so only what a deadline or a step cap cut off runs again.
# Exit status: 0 when every step of the plan is complete, 3 when it stopped
# early (deadline or step cap; rerun to continue), 75 when vLLM or the
# simulator stayed down, anything else when a step failed.
#
# Unattended safety:
#   - Before starting vLLM it waits until every GPU of the container has
#     NEED_MIB free (default 31000; vLLM takes 0.75 of a 40 GB card), polling
#     every 5 min until the deadline, so a GPU someone else holds delays the
#     night instead of crashing it.
#   - A run that stops because the endpoint is down (exit 75, runner.py:
#     infrastructure failures are never scored) makes it restart the
#     container and resume the step, up to MAX_RESTARTS (default 2) times.
#
# Environment: VLLM_CONTAINER (default vllm-35b-thesis, made by
# shell_scripts/make_thesis_container.sh), MODEL (default qwen3.5-35b-a3b),
# KEEP_VLLM=1 to leave the container running, PYTHON (default the repo's
# .venv/bin/python, so no venv needs activating). A step whose config has no
# user_base_url uses the gpt-4o user simulator and needs OPENAI_API_KEY (read
# from .env).
#
# Run it inside tmux (tmux new -s night; detach with Ctrl-b d). Do not
# git pull while it runs: bash reads the script as it goes.
set -euo pipefail
# The whole script is one function, read in full before it runs, so a git
# pull that changes this file cannot affect a copy that is running.
main() {

VLLM_CONTAINER="${VLLM_CONTAINER:-vllm-35b-thesis}"
MODEL="${MODEL:-qwen3.5-35b-a3b}"
NEED_MIB="${NEED_MIB:-31000}"
MAX_RESTARTS="${MAX_RESTARTS:-2}"
PLAN_FILE=
UNTIL=
FOR=
STEP_MAX=
for a in "$@"; do
  case "$a" in
    --until=*) UNTIL="${a#--until=}" ;;
    --for=*) FOR="${a#--for=}" ;;
    --step-max=*) STEP_MAX="${a#--step-max=}" ;;
    -*) sed -n '2,46p' "$0"; exit 2 ;;
    *) PLAN_FILE="$a" ;;
  esac
done
[ -n "$PLAN_FILE" ] || { sed -n '2,46p' "$0"; exit 2; }
[ -f "$PLAN_FILE" ] || { echo "no such plan file: $PLAN_FILE"; exit 2; }
PLAN_FILE="$(cd "$(dirname "$PLAN_FILE")" && pwd)/$(basename "$PLAN_FILE")"
for v in "$FOR" "$STEP_MAX"; do
  case "$v" in ""|*[!0-9]*) [ -z "$v" ] || { echo "want whole minutes, got '$v'"; exit 2; } ;; esac
done
cd "$(dirname "$0")/.."

# The harness's own Python: the repo's .venv when there is one, so a night
# does not depend on the shell having activated it (the box's /usr/bin/python3
# is 3.8 without the harness's packages). PYTHON overrides it.
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=python3; fi
fi
"$PY" -c "import langchain, agents, tau_bench, litellm" 2>/dev/null \
  || { echo "$PY cannot import the harness's packages; create .venv (pip install -e .) or set PYTHON"; exit 2; }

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
    || { echo "--until: cannot parse '$UNTIL' (want HH:MM or a date -d string)"; exit 2; }
  if [ "$DEADLINE" -le "$(date +%s)" ]; then
    # a bare HH:MM that has passed today means tomorrow; a full date is over
    case "$UNTIL" in
      [0-9]:[0-9][0-9]|[0-9][0-9]:[0-9][0-9]) DEADLINE=$((DEADLINE + 86400)) ;;
      *) echo "--until=$UNTIL has already passed"; exit 3 ;;
    esac
  fi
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
docker inspect "$VLLM_CONTAINER" >/dev/null 2>&1 \
  || { echo "no container $VLLM_CONTAINER (shell_scripts/make_thesis_container.sh)"; exit 2; }

export PYTHONUNBUFFERED=1
mkdir -p logs
LOG="logs/night_$(date +%Y%m%dT%H%M%S).log"
log() { echo "[$(date)] $*" | tee -a "$LOG"; }
{ echo "plan: $PLAN_FILE (${#steps[@]} steps)"
  echo "deadline: $(date -d "@$DEADLINE")${STEP_MAX:+, step cap $STEP_MAX min}"
  echo "log: $LOG"
  # the serving setup, for the record (methods chapter, reproducibility)
  docker inspect -f 'container {{.Name}}: image {{.Config.Image}}, GPUs {{range .HostConfig.DeviceRequests}}{{.DeviceIDs}}{{end}}, args {{join .Config.Cmd " "}}' "$VLLM_CONTAINER"
  echo "harness commit: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' (uncommitted changes!)')"
} | tee -a "$LOG"

stop_vllm() {
  echo
  echo "[$(date)] stopping container $VLLM_CONTAINER"
  docker stop "$VLLM_CONTAINER" >/dev/null && echo "[$(date)] vLLM stopped" \
    || echo "[$(date)] docker stop $VLLM_CONTAINER FAILED -- stop it by hand"
}

# true once every GPU of the container has NEED_MIB free; false at the deadline
wait_for_gpus() {
  local ids short id free
  ids=$(docker inspect -f '{{range .HostConfig.DeviceRequests}}{{join .DeviceIDs " "}}{{end}}' "$VLLM_CONTAINER")
  [ -n "$ids" ] || return 0     # all GPUs: nothing specific to check
  while :; do
    short=""
    for id in $ids; do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$id" | tr -d ' ')
      [ "${free:-0}" -ge "$NEED_MIB" ] || short="$short GPU $id has ${free:-?} MiB free;"
    done
    [ -z "$short" ] && return 0
    if [ $(( DEADLINE - $(date +%s) )) -le 300 ]; then
      log "deadline reached while waiting for GPUs:$short"; return 1
    fi
    log "waiting for GPUs (need $NEED_MIB MiB each):$short checking again in 5 min"
    sleep 300
  done
}

# true once vLLM serves MODEL; false if the container exits or the deadline passes
wait_for_vllm() {
  until curl -s localhost:8000/v1/models | grep -q "$MODEL"; do
    if [ "$(docker inspect -f '{{.State.Running}}' "$VLLM_CONTAINER")" != true ]; then
      log "$VLLM_CONTAINER exited during startup; see: docker logs $VLLM_CONTAINER"
      return 1
    fi
    [ "$(date +%s)" -lt "$DEADLINE" ] || { log "deadline reached while vLLM was starting"; return 1; }
    sleep 10
  done
}

if [ "$(docker inspect -f '{{.State.Running}}' "$VLLM_CONTAINER")" != true ]; then
  wait_for_gpus || exit 3
  [ "${KEEP_VLLM:-0}" = 1 ] || trap stop_vllm EXIT
  log "starting $VLLM_CONTAINER"
  docker start "$VLLM_CONTAINER" >/dev/null
else
  [ "${KEEP_VLLM:-0}" = 1 ] || trap stop_vllm EXIT
  log "$VLLM_CONTAINER already running"
fi
wait_for_vllm || exit 75
log "vLLM serving $MODEL"

stopped_early=0
infra_down=0
for step in "${steps[@]}"; do
  name="${step%%|*}"; args="${step#*|}"
  restarts=0
  while :; do
    left=$(( DEADLINE - $(date +%s) ))
    if [ "$left" -le 0 ]; then
      log "deadline reached; not starting $name"; stopped_early=1; break 2
    fi
    limit=$left; capped=0
    if [ -n "$STEP_MAX" ] && [ $(( STEP_MAX * 60 )) -lt "$left" ]; then
      limit=$(( STEP_MAX * 60 )); capped=1
    fi
    log "step $name: $args"
    rc=0
    # --foreground keeps Ctrl-C working; at the deadline or the step cap the
    # sweep gets SIGINT and loses only the episodes in flight
    # shellcheck disable=SC2086  # args is a list of sweep.py arguments
    timeout --foreground -s INT -k 120 "$limit" \
      "$PY" scripts/sweep.py $args --resume 2>&1 | tee -a "$LOG" || rc=$?
    if [ "$rc" = 124 ] || [ "$rc" = 137 ]; then
      stopped_early=1
      if [ "$capped" = 1 ] && [ "$(date +%s)" -lt "$DEADLINE" ]; then
        log "step cap of $STEP_MAX min reached during $name; moving on (a rerun resumes it)"
        continue 2
      fi
      log "deadline reached during $name; rerun to resume"; break 2
    fi
    # 75 = runner.INFRA_EXIT_CODE, passed on by sweep.py: the run stopped
    # because vLLM or the simulator kept failing, not because of the arm
    if [ "$rc" = 75 ]; then
      if [ "$restarts" -lt "$MAX_RESTARTS" ]; then
        restarts=$((restarts + 1))
        log "endpoint down during $name: restarting $VLLM_CONTAINER (restart $restarts of $MAX_RESTARTS), then resuming"
        docker restart "$VLLM_CONTAINER" >/dev/null || true
        wait_for_vllm || { infra_down=1; break 2; }
        continue
      fi
      log "endpoint still failing after $MAX_RESTARTS restarts; stopping"
      infra_down=1; break 2
    fi
    [ "$rc" = 0 ] || exit "$rc"
    log "done: $name"
    break
  done
done

if [ "$infra_down" = 1 ]; then exit 75; fi
if [ "$stopped_early" = 1 ]; then log "stopped early; rerun the same command to resume"; exit 3; fi
log "all ${#steps[@]} steps of the plan are complete"
}
main "$@"
