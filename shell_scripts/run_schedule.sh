#!/usr/bin/env bash
# Run one plan over several time windows (e.g. a week of nights) from one command.
#
#   bash shell_scripts/run_schedule.sh shell_scripts/plans/thesis.txt \
#     --step-max=240 \
#     --window="now|2026-11-13 09:00" \
#     --window="2026-11-13 22:00|2026-11-16 09:00"
#
# In each window it calls shell_scripts/run_night.sh; between windows it sleeps
# with the GPUs free. A window is "START|END" (anything `date -d` reads; "now" for
# START), and windows that have ended are skipped. Options after the plan are
# passed to run_night.sh. It stops when the plan is complete, or when a step fails
# for a reason a later window would not fix. Run it inside tmux.
set -euo pipefail
# The whole script is one function, read in full before it runs, so a git
# pull that changes this file cannot affect a copy that is running.
main() {

PLAN=
windows=()
night_args=()
for a in "$@"; do
  case "$a" in
    --window=*) windows+=("${a#--window=}") ;;
    --*) night_args+=("$a") ;;
    *) PLAN="$a" ;;
  esac
done
[ -n "$PLAN" ] && [ "${#windows[@]}" -gt 0 ] || { sed -n '2,/^[^#]/{/^#/p;}' "$0"; exit 2; }
[ -f "$PLAN" ] || { echo "no such plan file: $PLAN"; exit 2; }
cd "$(dirname "$0")/.."

# check every window before sleeping through the first one
for w in "${windows[@]}"; do
  case "$w" in *"|"*) ;; *) echo "window without '|': $w"; exit 2 ;; esac
  for t in "${w%%|*}" "${w#*|}"; do
    date -d "$t" +%s >/dev/null 2>&1 || { echo "cannot read time '$t' in window '$w'"; exit 2; }
  done
done

echo "[$(date)] schedule for $PLAN:"
for w in "${windows[@]}"; do echo "    ${w%%|*}  ->  ${w#*|}"; done

for w in "${windows[@]}"; do
  start=$(date -d "${w%%|*}" +%s); end=$(date -d "${w#*|}" +%s)
  now=$(date +%s)
  if [ "$end" -le "$now" ]; then
    echo "[$(date)] window ${w} is over; skipping"; continue
  fi
  if [ "$start" -gt "$now" ]; then
    echo "[$(date)] sleeping until $(date -d "@$start") (GPUs free)"
    sleep $(( start - now ))
  fi
  echo "[$(date)] window open until $(date -d "@$end")"
  rc=0
  bash shell_scripts/run_night.sh "$PLAN" --until="$(date -d "@$end" '+%Y-%m-%d %H:%M:%S')" \
    ${night_args[@]+"${night_args[@]}"} || rc=$?
  case "$rc" in
    0) echo "[$(date)] plan complete"; exit 0 ;;
    3) echo "[$(date)] window ended; the plan continues in the next one" ;;
    75) echo "[$(date)] vLLM or the simulator stayed down; trying again in the next window" ;;
    *) echo "[$(date)] run_night.sh failed (exit $rc); stopping the schedule"; exit "$rc" ;;
  esac
done
echo "[$(date)] last window over; the plan is not complete. Rerun with new windows to continue (it resumes)."
exit 3
}
main "$@"
