#!/usr/bin/env bash
# Run one or more arms, then shut vLLM down.
#
#   ./shell_scripts/run_and_shutdown.sh configs/vllm_test.yaml single multi_homogeneous
#   KEEP_VLLM=1 ./shell_scripts/run_and_shutdown.sh configs/vllm_smoke.yaml single
#
# Arms run SEQUENTIALLY, each at the config's concurrency. That is deliberate:
# with one vLLM endpoint the GPU is the bottleneck, so running arms in parallel
# adds no throughput but does make them contend with each other -- which makes
# latency incomparable between arms. Sequential arms at identical concurrency
# keep conditions identical, which is what the comparison needs.
#
# KEEP_VLLM=1 skips the shutdown.
set -uo pipefail

CONFIG="${1:-}"
shift || true
ARMS=("$@")

if [[ -z "$CONFIG" || ${#ARMS[@]} -eq 0 ]]; then
    echo "usage: $0 <config.yaml> <arm> [arm ...]" >&2
    echo "arms: single multi_homogeneous multi_orchestrator_writes" >&2
    echo "      multi_transaction_reads multi_stateful_digest" >&2
    echo "      multi_stateful_full multi_stateful_ledger" >&2
    exit 2
fi
[[ -f "$CONFIG" ]] || { echo "no such config: $CONFIG" >&2; exit 2; }

cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SUMMARY="logs/run_${STAMP}.txt"

note() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$SUMMARY"; }

# A multi-hour run over SSH dies on disconnect: the shell sends SIGHUP to the
# foreground process group. Ignoring HUP here protects this script, but not the
# python children, so tmux (or nohup) is still the real answer.
trap '' HUP

if [[ -t 1 && -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    note "WARNING: running in a terminal with no tmux/screen detected."
    note "         If you disconnect, this run will be killed. Prefer:"
    note "             tmux new -s run   # then run this, Ctrl-B d to detach"
    note "         Check vLLM is also detached -- if it was started in a"
    note "         foreground SSH session it dies on disconnect too."
    note "         Continuing in 10s; Ctrl-C to abort."
    sleep 10
fi

note "config: $CONFIG"
note "arms  : ${ARMS[*]}"
note "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    note "WARNING: OPENAI_API_KEY is unset. The tau-bench user simulator needs"
    note "         it even when the agent is fully local. Every episode will fail."
fi

FAILED=()
for arm in "${ARMS[@]}"; do
    LOG="logs/${STAMP}_${arm}.log"
    note "=== starting $arm  (log: $LOG)"
    START=$SECONDS
    if python scripts/run.py "$CONFIG" \
            --framework langgraph --architecture "$arm" >"$LOG" 2>&1; then
        note "    done in $(( (SECONDS-START)/60 ))m"
        # last line of the printed summary that carries the headline numbers
        grep -E '"success_rate"|"n_rate_limited"|"mean_cost_usd"' "$LOG" \
            | tail -3 | sed 's/^/    /' | tee -a "$SUMMARY"
    else
        note "    FAILED (exit $?) -- see $LOG"
        tail -5 "$LOG" | sed 's/^/    /' | tee -a "$SUMMARY"
        FAILED+=("$arm")
    fi
done

note "failed arms: ${FAILED[*]:-none}"

if [[ -n "${KEEP_VLLM:-}" ]]; then
    note "KEEP_VLLM set -- leaving vLLM running"
    exit $(( ${#FAILED[@]} > 0 ))
fi

# --- shut vLLM down -------------------------------------------------------
PIDS=$(pgrep -f 'vllm[ ._].*serve|vllm\.entrypoints' || true)
if [[ -z "$PIDS" ]]; then
    note "no vLLM process found; nothing to shut down"
else
    note "shutting down vLLM, pids: $PIDS"
    ps -o pid,etime,command -p $PIDS 2>/dev/null | sed 's/^/    /' | tee -a "$SUMMARY"
    kill -TERM $PIDS 2>/dev/null
    for _ in $(seq 30); do
        sleep 1
        pgrep -f 'vllm[ ._].*serve|vllm\.entrypoints' >/dev/null || break
    done
    LEFT=$(pgrep -f 'vllm[ ._].*serve|vllm\.entrypoints' || true)
    if [[ -n "$LEFT" ]]; then
        note "still alive after 30s, sending KILL: $LEFT"
        kill -KILL $LEFT 2>/dev/null
    fi
    note "vLLM stopped"
fi

note "summary written to $SUMMARY"
exit $(( ${#FAILED[@]} > 0 ))
