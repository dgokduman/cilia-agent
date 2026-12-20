#!/usr/bin/env bash
# Privacy-safe demo for the instructor (public BBBC038 nuclei data, no patient data): the real LLM agent plans
# trials with its tools, each trial is a REAL short Ultralytics training (tiny space: yolov8n-seg, 320 px, 3 or 5
# epochs), the agent reflects, and the best checkpoint's masks are drawn next to the ground truth.
#
#   scripts/demo_bbbc038.sh [BUDGET_GPU_S]     # default 300; about 6-8 min on an M4 Pro (MPS) incl. LLM time
#
# Output: campaigns/viva_<stamp>/ (agent transcript, trials) and ~/cilia_private/visualizations/bbbc038_demo/
# (panels, contact sheet, index.html). BBBC038 is public, so its panels may be shown in a talk or video.
# Note: the agent's task sentence still describes cilia (viva_demo.py has no option for it).
set -euo pipefail
cd "$(dirname "$0")/.."
BUDGET="${1:-300}"
DATA="$HOME/datasets/bbbc038/yolo_v1"

before=$(ls -d campaigns/viva_* 2>/dev/null | sort | tail -1 || true)
.venv/bin/python scripts/viva_demo.py --real-train --data "$DATA/data.yaml" --device mps --budget "$BUDGET"
run=$(ls -d campaigns/viva_* | sort | tail -1)
[[ "$run" != "$before" ]] || { echo "no new demo run found" >&2; exit 1; }
sr=$(ls "$run"/*/r0/search_result.json | head -1)
weights=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['selected_weights_path'])" "$sr")
echo "best checkpoint of the demo: $weights"

.venv/bin/python scripts/visualize_predictions.py --dataset "$DATA" --split val \
  --weights "agent_best=$weights" --imgsz-for agent_best=320 \
  --n 8 --seed 0 --extremes 1 --out "$HOME/cilia_private/visualizations/bbbc038_demo"
echo "gallery: $HOME/cilia_private/visualizations/bbbc038_demo/index.html"
