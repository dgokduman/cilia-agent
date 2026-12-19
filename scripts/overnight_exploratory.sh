#!/usr/bin/env bash
# Overnight EXPLORATORY campaign (not pre-registered; main_v1 is untouched): llm_reflection, then TPE, the same
# wider search space and the same GPU budget each (configs/exploratory/). Keeps the Mac awake and stops the
# campaign at a wall-clock deadline so finished trials are kept even if the night runs out.
#
#   scripts/overnight_exploratory.sh [DEADLINE]      # DEADLINE as HH:MM (next occurrence), default 07:30
#
# Resumable: run it again after a crash; finished runs are skipped (add --restart-run via EXTRA_ARGS to redo a
# half-finished run). Log: campaigns/overnight_exploratory_v1/logs/ (+ stdout of this script).
set -euo pipefail
cd "$(dirname "$0")/.."

DEADLINE="${1:-07:30}"
CAMPAIGN_ID="${CAMPAIGN_ID:-overnight_exploratory_v1}"
export CILIA_DATA_YAML="${CILIA_DATA_YAML:-$HOME/datasets/cilia/yolo_v1/data.yaml}"
export CILIA_PILOT_COSTS="results/exploratory_v1/pilot_costs.json"

[[ -f "$CILIA_PILOT_COSTS" ]] || { echo "missing $CILIA_PILOT_COSTS (run the exploratory pilot first)" >&2; exit 1; }

now=$(date +%s)
end=$(date -j -f "%H:%M" "$DEADLINE" +%s)
(( end <= now )) && end=$(( end + 86400 ))
echo "deadline $(date -r "$end" '+%a %H:%M') ($(( (end - now) / 60 )) min from now)"

caffeinate -i -s .venv/bin/python scripts/run_campaign.py \
  --config configs/exploratory/campaign.yaml \
  --space configs/exploratory/search_space.yaml \
  --campaign-id "$CAMPAIGN_ID" ${EXTRA_ARGS:-} &
pid=$!

# watchdog: SIGINT at the deadline (the current trial's worker is killed, finished trials stay on disk),
# SIGTERM two minutes later if it is still running
(
  while kill -0 "$pid" 2>/dev/null && (( $(date +%s) < end )); do sleep 30; done
  if kill -0 "$pid" 2>/dev/null; then
    echo "deadline reached: stopping the campaign" >&2
    pkill -INT -P "$pid" 2>/dev/null || true
    kill -INT "$pid" 2>/dev/null || true
    sleep 120
    kill -TERM "$pid" 2>/dev/null || true
  fi
) &
watchdog=$!

status=0
wait "$pid" || status=$?
kill "$watchdog" 2>/dev/null || true
echo "campaign exit status $status at $(date '+%a %H:%M')"
exit "$status"
