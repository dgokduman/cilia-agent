#!/usr/bin/env bash
# After the exploratory campaign: tables + the same mask visualisation for the new best models (validation only).
#
#   scripts/overnight_postprocess.sh            # run once the campaign has finished (or was stopped)
#
# 1. scripts/exploratory_report.py -> results/exploratory_v1/{trials.csv,trials.md,summary.json,anytime.png,best_weights.json}
# 2. visualize_predictions.py on the val split, CPU, same seeded sample as the main_v1 gallery (--n 16 --seed 0):
#    the best checkpoint of each exploratory method, the best main_v1 selection of llm_reflection and of tpe, and the
#    earlier study's checkpoint as a flagged historical reference (likely trained on our frames; never selectable).
#    Panels go to ~/cilia_private/visualizations/ (outside the repo); only an aggregate summary.json is copied in.
set -euo pipefail
cd "$(dirname "$0")/.."
CID="${CAMPAIGN_ID:-overnight_exploratory_v1}"
CDIR="campaigns/$CID"
OUT_PRIV="$HOME/cilia_private/visualizations"
LOWPRI=(nice -n 5 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4)  # GPU is free after the campaign

.venv/bin/python scripts/exploratory_report.py --campaign-id "$CID"

args=()
while IFS=$'\t' read -r label path imgsz; do
  args+=(--weights "$label=$CDIR/$path" --imgsz-for "$label=$imgsz")
done < <(.venv/bin/python - <<'PY'
import json
for m, w in json.load(open("results/exploratory_v1/best_weights.json")).items():
    print("exp_" + m, w["weights"], w["imgsz"], sep="\t")
PY
)
[[ ${#args[@]} -gt 0 ]] || { echo "no exploratory best weights found" >&2; exit 1; }

# best main_v1 selections (by val) for context: llm_reflection r2 and tpe r2
args+=(--from-selections results/main_v1/selections.json --campaign-dir campaigns/main_v1
       --methods llm_reflection,tpe --repeats 2)
HIST="$HOME/cilia_private/historical/best_99.pt"
if [[ -f "$HIST" ]]; then
  args+=(--weights "best99_historical=$HIST" --imgsz-for best99_historical=640 --historical best99_historical)
fi

"${LOWPRI[@]}" .venv/bin/python scripts/visualize_predictions.py "${args[@]}" \
  --split val --n 16 --seed 0 --extremes 2 --threads 4 --out "$OUT_PRIV/exploratory_val"
"${LOWPRI[@]}" .venv/bin/python scripts/visualize_predictions.py "${args[@]}" \
  --split val --n all --no-panels --threads 4 --out "$OUT_PRIV/exploratory_val_all" \
  --repo-summary results/exploratory_v1/visual_error_analysis/exploratory_val_summary.json
echo "postprocess done at $(date '+%H:%M')"
