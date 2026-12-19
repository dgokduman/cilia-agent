# Exploratory extension `overnight_exploratory_v1` (written before the run, 2026-12-19)

This is **not** part of the pre-registered study (`docs/PROTOCOL.md`, tag `protocol-v1`). `main_v1`, its frozen
selections (`selections-frozen`), its single test evaluation and the paper's main conclusion are untouched.

## Why
After `main_v1`, three questions were open: (1) does a wider space (YOLOv8 and YOLO11, sizes n/s/m, up to 100
epochs, lr0 up to 0.01, the earlier study's value) close part of the gap to the earlier study's numbers;
(2) does the agent use its learning-curve tool when it is nudged to (in `main_v1` it never called
`get_trial_curve`); (3) does the agent still trail TPE at an equal, larger budget.

## What runs
- Methods: `llm_reflection`, then `tpe`, **1 repeat**, the same budget of 10,800 GPU-s each, the same search
  space (`configs/exploratory/search_space.yaml`: 6 models x {512, 640} px x {10, 20, 30, 50, 75, 100} epochs x
  lr0 {0.0003, 0.001, 0.003, 0.01} x {light, default, heavy}), the same data split, fixed training arguments
  and augmentation profiles as `main_v1`, and COCO-pretrained weights (never the earlier study's checkpoint).
- The agent's cost model comes from a new 2-epoch pilot over the 12 model x size cells
  (`results/exploratory_v1/pilot_costs.json`); the v1 pilot file is unchanged. 768 px was not piloted (time).
- Agent changes, behind config flags that are off in v1 (`configs/exploratory/campaign.yaml`):
  `diagnostics_in_state` (a numeric learning-curve diagnosis of the latest and best trial in each state
  message: best epoch, gain over the last third of the epochs, still improving yes/no, val loss, mask P/R) and
  `require_curve_before_run` (once per decision, a `run_trial` that comes before any `get_trial_curve` call is
  answered with a request to look at a curve first; the next `run_trial` is accepted as it is, the nudge is
  never a repair and never fails a decision). `max_turns_per_decision` 8 instead of 6 to leave room for it.
  The LLM, its digest and decoding settings, reflection memory and all budget rules are those of `main_v1`.
- TPE gets the same space and budget but none of the agent changes (they do not apply to it). No history is
  shared between the two methods.

## Rules
- **Validation only.** The held-out test split is not used tonight; nothing here is a test result.
- Selection metric: validation mask mAP50-95 of the best checkpoint (as in `main_v1`); mask mAP50 and
  precision/recall are reported next to it, never in its place.
- One repeat per method: any difference between the two methods is a single observation, not evidence of
  superiority. Results go in a separate table and section, never into the `main_v1` tables.
- A wall-clock deadline (07:30) stops the campaign; finished trials are kept and reported as they are, a cut
  run is reported as cut.
- The earlier study's checkpoint (`best_99.pt`) is scored on our validation split for context only, labelled
  as a likely leak (its training data probably include our frames); it is never a selectable model.
- Images, masks and per-image outputs stay in a private folder outside the repository; only aggregate
  numbers are committed.
