# main_v1 diagnosis: why the search did not reach the historical scores

Scope: **validation split only** (200 frames, 7 recordings, recording-disjoint from train). No test data was read.
Historical numbers are tagged **[H] = "historical, likely trained on our frames (leak) - not comparable"**.
All numbers are in `diagnostics.json`; per-trial curves are in `trials_curves.csv`; figures (copies) in `figures/`. This file was checked by three
independent verifiers (numbers, inference, code) on 2026-12-20; their corrections are applied.

## 1. Re-validation of the 18 selections (CPU, `model.val(split='val', batch=8, workers=0)`)

| method (mean of 3) | box mAP50 | box mAP50-95 | mask mAP50 | mask mAP50-95 |
|---|---|---|---|---|
| llm_reflection | 0.796 | 0.365 | 0.809 | **0.342** |
| llm_no_reflection | 0.790 | 0.360 | 0.803 | 0.318 |
| random | 0.752 | 0.340 | 0.783 | 0.328 |
| tpe | 0.776 | 0.354 | 0.812 | 0.339 |
| ref_defaults (50 ep) | 0.771 | 0.356 | 0.791 | 0.327 |
| ref_manual (50 ep) | 0.765 | 0.349 | 0.794 | 0.328 |

All 18 SHA-256 values match. The recorded val mask mAP50-95 is reproduced: max |delta| 0.0002 (one n-seg
checkpoint), mean 1e-5. Best single checkpoint: llm_reflection-r2-t02, mask 0.351 / mAP50 0.821. Total wall time 1842 s.
One selection (llm_reflection-r1-t03, val 0.349) is a budget-truncated run (22 of 30 epochs); the selection rule
scores truncated trials, and its config still lists 30 epochs. These are the selected (best-on-val) checkpoints, so the
means are optimistic; the differences are small relative to the single-run SD of 0.014 (Section 3).

## 2. Historical `best_99.pt`, read-only

SHA-256 equals the full digest recorded in `docs/PROTOCOL.md` (change log, 2026-12-19). Pickle scan (no execution):
**PASS**, i.e. no disallowed or unresolved globals: 26 globals, all `torch.*`, `ultralytics.*`,
`collections.OrderedDict` or `__builtin__.set`. (The scanner does not check for duplicate zip members or a non-zip
prefix, and its allowlist is prefix-based.)

Recipe: YOLOv8s-seg (COCO-pretrained), built by Ultralytics 8.3.15 with the lighter DWConv classification head
(10.49M parameters vs 11.79M for our s-seg). AdamW lr0 0.01, lrf 0.001, warmup_bias_lr 0.1, 100 epochs with patience
20, mosaic 0, scale 0.5, translate 0.1, hsv_v 0.4, hsv_s 0.7, hsv_h 0.015, overlap_mask true. All 83 of our trials ran
lrf 0.01, warmup_bias_lr 0, patience 0, hsv_s = hsv_h = 0 and overlap_mask false, under 8.4.239.

- **[H] on our val:** box 0.974 / 0.623, **mask 0.974 / 0.508** (mAP50 / mAP50-95); mask P 0.966, R 0.945
  (box P 0.957, R 0.950).
- **[H] on our train split:** box 0.978 / 0.623, mask 0.974 / 0.454. Our best checkpoint: train box 0.562, mask
  0.954 / 0.421; val box 0.361, mask 0.821 / 0.351.
- [H] shows no train-to-val drop (box mAP50-95 0.623 -> 0.623, mask 0.454 -> 0.508), while ours drops (box
  0.562 -> 0.361, mask 0.421 -> 0.351) even though val objects are smaller. This is **consistent with** [H] having trained
  on most of our val frames or near-copies of them. It is not proof: its training list is not available. The mask
  "val > train" is partly a property of the val split (mask minus box mAP50-95 rises on val for both models: +0.053 for
  [H], +0.131 for ours).
- **Embedded (its own val split, provenance unverified):** mask 0.957 / 0.441. Its stored curve: mask mAP50-95 stayed
  near 0 (0.005-0.006) through epoch 10 and had recovered to 0.26 by epoch 20 (intermediate epochs were not
  extracted), then 0.267 at 30, 0.319 at 50, 0.401 at 75 and 0.441 at 100, still rising at the end. The early collapse
  fits lr0 0.01 + warmup_bias_lr 0.1 but was not tested. The unit of that split (frame or recording) is unverified.

## 3. Learning curves (83 trials: 77 search including 5 budget-truncated, plus 6 references; figs 1-3)

- 10 -> 20 epochs helped; 20 -> 30 is unresolved. Main-effects OLS on the 72 completed search trials (truncated runs
  and references excluded; adaptive, unbalanced design): against 10 epochs, 20 ep gives +0.017 +- 0.005 and 30 ep
  +0.024 +- 0.004 mask mAP50-95; 30 vs 20 is +0.007 +- 0.005. For mask mAP50 the gains are +0.031 and +0.039. With the
  5 truncated runs included, the 20-epoch effect falls to about +0.002.
- 50 epochs showed no measurable gain. Same config (s-seg, 640, lr0 1e-3, light): 10/20/30 ep 0.317 / 0.346 / 0.341
  (one run each) vs **50 ep 0.328 +- 0.016 (3 seeds)**; mask mAP50 0.766 / 0.802 / 0.818 vs 0.794. The 20-50 differences
  are within the run-to-run SD of 0.014.
- None of the 6 references met the still-improving rule (slope t >= 2 and best epoch in the last 20 %); two ref_defaults
  runs peaked at epochs 44 and 48 of 50 with a positive but non-significant slope. 5 of 6 show loss divergence: val seg
  loss rose from an early minimum while train seg loss kept falling (ref_manual: minimum at epochs 7-11, then +0.48 to
  +0.57 by epoch 50; fig 3). Mask mAP50-95 still peaked late (epochs 35-48) and lost only 0.012-0.026 by the final epoch,
  so the rising val loss did not mean falling mAP. Among search trials, 35 % of 10-epoch runs (7/20) and 15 % of
  completed 20/30-epoch runs (8/52) were still improving at the end.
- **Noise floor:** replicate runs of the same config differ with a pooled SD of 0.014 mask mAP50-95 (0.019 for mAP50;
  16 configs, dof 29), equal to the OLS residual SD. The epoch kept as best.pt is on average 0.003 below the best epoch
  on the curve.

## 4. Data and labels (aggregates)

- Size: train has 596 frames and 1005 instances, val 200 and 399. Empty frames: 14 train, 6 val.
- Label defects: none out-of-bounds, degenerate, tiny (< 50 px²) or duplicated (IoU > 0.9). Self-intersecting:
  9 train, 1 val.
- **Objects are small, and smaller in val.** Median area is 750 px² in train vs 592 px² in val; 82 % vs 93 % are
  below 32² px. The median short side is 28 px in val, about 6 cells of the mask prototype at imgsz 640.
- Recording imbalance: one val recording holds 184 of 399 instances, and the top 3 hold 91 %.
- No val frame is within pHash distance 4 of a train frame.

## 5. Gap decomposition

Gaps from our best val (0.351): 0.090 to [H]'s own-split 0.441 (different split, not comparable) and 0.156 to [H] on
our val (0.508). The contribution column is a judgment, not a measurement; no share was computed.

| # | Hypothesis | Evidence | Contribution (judgment, not measured) | Confidence |
|---|---|---|---|---|
| f | **Leak / eval set** | Our 996 frames are the earlier study's Supervisely export (PROTOCOL Sec. 0.2, item 2). That study reportedly split them 796/200; the split unit and which run best_99.pt belongs to are unverified. If best_99.pt trained on those 796 frames, at least 200 of our 400 val+test frames were in its training set (about 160 of our 200 val frames under a random frame split). Frames come in short clips of near-copies (572 of 596 train frames have a pHash near-copy within train). [H] shows no train -> val drop (box 0.623 / 0.623) while ours drops 0.562 -> 0.361. On our train split the mask gap is 0.033, against 0.156 on val (the same observation, not separate evidence). | unquantified; plausibly the largest part | high that [H]'s scores on our splits are optimistic and not comparable; size of the effect not measured |
| e | **Metric confusion** | The report's 0.36 is listed as a mask mAP (metric type to be confirmed). The external-set figures 0.317 (box) / 0.232 (mask) mAP50-95 come from the earlier study's final log of "an existing model" (PROTOCOL change log, 2026-12-19), not verified to be best_99.pt. 8.3 vs 8.4 fitness changes the best-epoch pick in 7 of 78 completed runs; effect about 1e-4. 8.3's overlap-mask GT touches 20 % of val instances; not measured. | large for the headline numbers; ~0 for best-epoch choice (measured); overlap-GT effect not measured | high |
| a | Training length | Within our recipe, no measurable gain beyond 20-30 ep (Section 3). For [H]'s recipe, unknown: its own-split curve rose 0.319 -> 0.441 from epoch 50 to 100. | within our recipe ~0; for [H]'s recipe unknown | medium (our recipe only) |
| b | Model size | [H] is YOLOv8s-seg built by 8.3.15 with the lighter DWConv classification head (10.49M vs 11.79M params): same scale, not larger. n -> s adds +0.027 +- 0.004. m-seg was not tested. | 0 | high |
| c | lr0 | Within 3e-4 to 3e-3 the effect is <= 0.01 (1e-3 and 3e-3: +0.009 and +0.007 over 3e-4, SE 0.005). lr0 0.01, lrf 0.001 and warmup_bias_lr 0.1 were not tested. | unknown | medium |
| d | Augmentation | Within our space: default vs light +0.009 +- 0.004, heavy vs light +0.001 +- 0.004 (mask mAP50 +0.032). [H] ran mosaic 0 but with our 'default' scale, translate and hsv_v (0.5 / 0.1 / 0.4), plus hsv_s 0.7 and hsv_h 0.015, which are 0 in all 83 of our trials: its augmentation lies outside our space. | unknown (within our space <= 0.01) | medium |
| g | Other untested recipe differences | lrf 0.001 vs 0.01, warmup_bias_lr 0.1 vs 0, patience 20 vs 0, overlap_mask true vs false in training, Ultralytics 8.3.15 vs 8.4.239. | unknown | - |

Conclusion: within our recipe, the search is not limited by epochs. The historical recipe was never run on our split,
so we cannot say how much of the gap it would close. [H]'s scores on our splits were probably obtained on frames it
trained on, or near-copies of them; they are optimistic and not comparable, and how much of the gap they explain was
not measured. The only historical figure on a set reported as independent is the earlier study's external set (mask
0.232, box 0.317); it comes from a model not verified to be best_99.pt, and the set's overlap with our recordings was
never checked. It cannot be compared directly with our frozen-test range of 0.18-0.23 (quoted from the brief, not
recomputed).

## 6. Recommendation for an exploratory campaign (select on val only)

- **imgsz 640, plus an exploratory 800/960 probe.** Resolution and model size are the two largest measured levers
  (512 -> 640 +0.032 +- 0.004; n -> s +0.027 +- 0.004; on mask mAP50 they tie, 0.041 vs 0.042). Frames are 720 px wide,
  so 800/960 upsample beyond native resolution; that is an untested hypothesis.
- **yolov8s-seg, plus yolov8m-seg as an untested extension.** s -> m was not measured; m costs about 2.6x the FLOPs.
  Epoch and lr evidence comes from n/s at 512-640 only.
- **Epochs 20 / 30 / 40** (not 100) within our recipe.
- **AdamW lr0 0.0005 / 0.001 / 0.002**, keeping warmup_bias_lr at 0.
- **Keep all three augmentation profiles.** On the selection metric, default vs light is +0.009 +- 0.004 and heavy vs
  light +0.001 +- 0.004; heavy helps only mask mAP50 (+0.032).
- Single-run SD is 0.014, so two single runs differ with SD 0.020: treat differences under about 0.04 as noise for
  single runs, and under about 0.03 with 2 seeds per arm (95 %).

## 7. Open or unverifiable

- Which run best_99.pt is, its training frame list, and whether the earlier split was by frame or by recording.
- The 796/200 split (restated only in docs/viva_prep.md), and the metric type of the report's 0.36.
- The external set's model identity and its overlap with our recordings.
- Leak and recipe shares are not quantified. Two val-only checks could narrow them: run the [H] recipe leak-free on our
  train split, and compare per-recording val scores for [H] and ours.

Rerun: header of `scripts/diagnose_main_v1.py`. Tests: `tests/test_diagnostics.py`.
