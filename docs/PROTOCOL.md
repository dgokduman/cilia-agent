# Pre-registered experimental protocol (protocol-v1)

**Status: binding since tag `protocol-v1` (the status line was not updated before tagging; see Section 14).** This protocol became binding when the students commit it together with the code,
the configs and `results/pilot_costs.json`, and tag the commit, **before the first run of the main
campaign**:

```
git tag -a protocol-v1 -m "Pre-registered protocol for main_v1"
```

After the tag, nothing in Sections 1-12 may change. Any change goes into the
[deviations log](#14-deviations-log) with its date and reason. The configuration files in `configs/` are
part of this protocol; where this text and a config file disagree, the config file is what ran, and the
disagreement is logged as a deviation.

## 0. Decisions and open items before tagging

### 0.1 Decided on 2026-12-18

| Item | Decision |
|---|---|
| Machine | One machine for everything: Apple M4 Pro, 48 GB unified memory, PyTorch MPS, `device: "mps"`. The Windows PC with the RTX 5070 is dropped. The paper must describe the same machine. |
| Main dataset | The cilia frames (Section 3.1), `dataset_id: cilia_v1`. The public BBBC038v1 set (Section 3.2) is the backup and the dataset of the viva demo. |
| `warmup_bias_lr` | 0.0 (Section 5) |
| `overlap_mask` | false (Section 5) |
| `max_det` | 1000 (Section 5) |
| Validation and test | One function, `trainers.validate.validate_weights`, for the re-validation of `best.pt` (the selection score) and for the test evaluation (Sections 7 and 10) |
| Provenance | Campaign fingerprint and clean-tree rule (Section 7, rule 11) |

### 0.2 To be fixed before tag `protocol-v1`

| # | Item | Decision |
|---|---|---|
| 1 | **Search space, budget and `min_trial_seconds`, calibrated from the cilia pilot on the Mac.** Run `scripts/pilot_costs.py` on the converted cilia data. The 108-cell grid (Section 4) and B = 1800 GPU-s were sized for an RTX 5070, and MPS is likely slower. Using the measured costs, check that each search still has room for several trials, and that the most expensive configuration fits the budget at all. Otherwise change the grid or the budget. Then copy the printed `min_trial_seconds` into `configs/campaign.yaml` (placeholder now: 90 s) and commit `results/pilot_costs.json`. | Grid unchanged (108 cells, Section 4). Cilia pilot on the M4 Pro (MPS, 596 train frames, `default` profile, 3 epochs): seconds per epoch n@512 11.16, n@640 17.06, s@512 19.16, s@640 27.91; overhead 4.5 s; cheapest config ~116 s, most expensive ~842 s. **B = 2400 GPU-s per search** (40 min; simulated E[Random trials] ~6), **`min_trial_seconds` = 130** (cheapest config + soft-stop reserve). `results/pilot_costs.json` sha256 `0b0e463d78c68975e8fb5acaac42cdbbdbdbbf3c5d4e5f17b79aeca8792fa026`. Decided 2026-12-18 (Dogukan, approved in chat). |
| 2 | **`dataset_id`.** `cilia_v1` (set in `configs/campaign.yaml`), confirmed once the labels from the earlier study are converted: counts in `results/data_summary.json`, data content hash from `check_env.py`. If the labels are not ready in time: `bbbc038_v1`, together with the BBBC038 `llm.task_description` from the comment in `campaign.yaml`, a new pilot, Section 3.2 as the main dataset, and the paper. | **`cilia_v1`.** Supervisely export of the earlier study: 996 frames (720x480, colour), 1754 polygons of class `cilia`, 20 empty frames, **25 source recordings** (3-second clips, 4 frames per clip). The external test set of the earlier study is not labelled, so the fallback of Section 3.1 is used: `--test-frac 0.2 --val-frac 0.2`. Seed 2 = the lowest of seeds 0-4 closest to 60/20/20 frames with >= 4 recordings in val and test (chosen on split counts only, before any training). Split: train 596 frames / 11 recordings / 1005 instances; val 200 / 7 / 399; test 200 / 7 / 350. |
| 3 | **References: epochs and seeds.** Now 50 epochs, seeds 0, 1, 2 and a cap of 3 h per training (Section 8). With the pilot's seconds per epoch for `yolov8s-seg@640`, check that the 6 trainings fit into the available nights and stay below the cap. Otherwise reduce the epochs or the seeds. | Unchanged: 50 epochs, seeds 0, 1, 2, 3 h cap. Pilot estimate ~23 min (`ref_defaults`) and ~19 min (`ref_manual`) per training, ~2.1 h for all six; they run right after the main campaign on the same machine. |
| 4 | `batch`: 16, or 8 if the pilot reports an out-of-memory error or a reduced batch. Keep `prompts.FIXED_BATCH` in sync. The same batch is used for the re-validation and the test evaluation. (`workers` has no effect on MPS.) | `batch: 16`. The pilot reported effective batch 16 for all four model@imgsz pairs (no OOM, no reduction). |
| 5 | Rule for the decision trace shown in the paper (Section 12) | The `llm_reflection` repeat whose selected validation mask mAP50-95 is the median of the three repeats (ties: lower repeat index). |
| 6 | `ref_manual`: was the original `args.yaml` of the earlier study found? If yes, use it and drop "approximate reconstruction". | Not found. `ref_manual` stays an approximate reconstruction (YOLOv8s-seg, AdamW, 640 px, light augmentation, lr0 0.001, 50 epochs). |
| 7 | First commit: the repository has no commit yet, and `main_v1` refuses to start on an uncommitted tree. Commit code, configs, docs and `results/pilot_costs.json`, then tag. | Done: code, configs, docs and `results/pilot_costs.json` are committed before the tag. |
| 8 | sha256 of the split file and the date and time of the `protocol-v1` tag | Split file sha256 `28b9e1b2f8f59af9b4dffe77eccc1699f119ba15c7b112a47b836dda151d9e7b`. Tag date/time: see `git show protocol-v1`. |

## 1. Research questions

- **RQ1.** Under the same wall-clock GPU budget, does an LLM agent that plans every training trial with an
  explicit hypothesis select segmentation models with a higher test mask mAP50-95 than random search and
  TPE?
- **RQ2.** Do written reflections, i.e. lessons kept in a small memory, improve the agent compared with the
  same agent without reflection?
- **RQ3 (descriptive).** How reliable and well calibrated are the agent's decisions? This covers invalid
  actions, repairs, budget use, and predicted against achieved validation scores.

## 2. Hypotheses and decision rules

| | Hypothesis (directional) | Comparison per repeat r |
|---|---|---|
| H1a | `llm_reflection` selects a better model than `random` | test mAP(LLM+R, r) - test mAP(Random, r) |
| H1b | `llm_reflection` selects a better model than `tpe` | test mAP(LLM+R, r) - test mAP(TPE, r) |
| H1c, H1d | the same for `llm_no_reflection` against `random` and `tpe` | as above |
| H2 | `llm_reflection` selects a better model than `llm_no_reflection` | test mAP(LLM+R, r) - test mAP(LLM-R, r) |

**Decision rule.** With R = 3 there are no significance tests: an exact two-sided Wilcoxon signed-rank
test on three pairs cannot go below p = 0.25.

- A difference is called **consistent** only if the paired difference has the same sign in all three
  repeats.
- It is reported together with its mean, minimum and maximum, and compared with the between-repeat standard
  deviation of the methods involved.
- Anything else is **inconclusive**. A null or negative result is reported in the same way as a positive
  one.

**Exploratory questions** (described, no confirmatory claim):

- E1: calibration of the predicted validation score (MAE, Spearman's rho).
- E2: does an agent lead appear early or grow during the search (any-time curves)?
- E3: agent reliability (invalid actions, repairs, proposal failures, reflection failures, truncated
  trials).
- E4: the drop from validation to test per method.
- E5: augmentation, i.e. how often the heavy profile appears among each search's best trials and what the
  lessons say about it.

## 3. Data

### 3.1 Cilia frames (main dataset, `cilia_v1`)

The frames are annotated microscopy frames of respiratory epithelium from an earlier, unpublished study.
They are patient data and are never part of the repository. The labels are that study's polygon
annotations of one class, `cilia`.

**Conversion.** `scripts/prepare_data.py convert` turns them into Ultralytics YOLO-seg format, in a folder
outside the repository:

- Only the outer polygon of each object is kept; holes are ignored and counted.
- Box-only label lines are skipped.

**Split.** Frames are assigned to train and validation by source video:

- whole recordings go to one side, by a seeded greedy rule (`--seed 2`, Section 0.2, item 2);
- the recording id is the file-name prefix before the clip/frame suffix (group regex in `results/data_summary.json`);
- frames whose video cannot be identified are an error, not single-frame groups;
- `prepare_data.py dedup` counts 64-bit perceptual-hash near-copies across the splits.

**Test set.** Planned: the independent external set of the earlier study, with frames from other videos
labelled only for evaluation. **Used: the fallback below**, because that external set turned out to be
unlabelled (Section 0.2, item 2). It is converted with `--test-src` into `data_test.yaml`. A
test video that also occurs in train/val is an error unless `--allow-test-overlap` is given, in which case it
is recorded in the summary.

**Fallback without the external set.** `convert --test-frac 0.2` (instead of `--test-src`) holds out whole
source recordings of `--src` as the test split before the train/val split: seeded greedy selection with a
local search, closest to 20% of the frames first and, among equally close choices, closest to 20% of the
instances. `--val-frac` is then a fraction of all frames, so `--test-frac 0.2 --val-frac 0.2` gives about
60/20/20. The test split is written to `data_test.yaml` exactly as with `--test-src`. The split file and
`results/data_summary.json` record `test_source` (`held_out_groups` or `external`) and, per split, the
frames, recordings, instances and empty frames.

**Records.** Counts go to `results/data_summary.json`. The split file (`splits/split_v1.csv`, hashed ids,
git-ignored) is identified by its sha256 (Section 0.2, item 8).

### 3.2 BBBC038v1 (public backup and viva demo dataset, `bbbc038_v1`)

Stage 1 of the 2018 Data Science Bowl nuclei set (CC0), prepared with `python -I scripts/prepare_bbbc038.py`
into `~/datasets/bbbc038/yolo_v1/` (summary: `results/bbbc038/data_summary.json`). It is the main dataset
only if Section 0.2, item 2 says so; otherwise it is used for development timings and the viva demo, and no
number from it is reported as a result. It currently gives:

| Split | Images | Instances | Most instances in one image | Note |
|---|---|---|---|---|
| train | 537 | 24,764 | 375 | |
| val | 133 | 4,697 | 199 | |
| test | 65 | 4,152 | 329 | the fixed `stage1_test` set |

The class is `nucleus`. The images are fluorescence, brightfield and histology images.

**Split.** The split uses `stage1_train` only. Image tiles that belong to one acquisition, and
near-duplicates, are joined into 274 groups. The groups are split as units, stratified by modality and image
size, with seed 0 and validation fraction 0.2. The split file `splits/bbbc038_split_v1.csv` is committed (it
holds public image ids only).

**Overlap with the test set.** It is reported, not removed: 4 test images near-duplicate validation images,
and 3 test images are tile neighbours of train/val images. The details are in
`results/bbbc038/data_summary.json`.

**If it becomes the main dataset**, `configs/campaign.yaml` needs `dataset_id: bbbc038_v1` and the BBBC038
`llm.task_description` (the agent's task sentence; the cilia sentence is the default), and the paper must
describe it. `max_det: 1000` (Section 5) already covers the densest images.

### 3.3 Rules for both datasets

- The training `data.yaml` contains train and val only, with **no `test` key**.
- The trainer refuses a yaml with a test key and pins `split="val"`.
- `data_test.yaml` is used only by `scripts/evaluate_test.py` (Section 10).
- `dataset_id` (in `configs/campaign.yaml`) and a **content fingerprint** of the training data are part of
  the campaign fingerprint (Section 7, rule 11). The fingerprint is a sha256 over the relative paths and
  contents of every train/val image and label and the class names; absolute paths never enter it, and the
  `.npy` disk cache is ignored.

## 4. Search space

`configs/search_space.yaml`: 2 x 2 x 3 x 3 x 3 = **108 configurations**, grid version `706f1543fff0`.
The same grid is shared by every search method. It is subject to the calibration of Section 0.2, item 1.

| Dimension | Values |
|---|---|
| `model` | `yolov8n-seg`, `yolov8s-seg` (COCO-pretrained) |
| `imgsz` | 512, 640 |
| `epochs` | 10, 20, 30 |
| `lr0` | 0.0003, 0.001, 0.003 |
| `augmentation_profile` | `light`, `default`, `heavy` (Section 6) |

## 5. Fixed training arguments

These come from `configs/fixed_train_args.yaml` and are identical for every trial of every method,
including the references.

| Argument | Value | Why |
|---|---|---|
| `optimizer` | AdamW | `optimizer=auto` would silently ignore `lr0` |
| `warmup_bias_lr` | 0.0 | the default 0.1 destroys the pretrained mask head with an explicit optimizer (below) |
| `pretrained` | true | COCO-pretrained `yolov8{n,s}-seg.pt` from Ultralytics; the earlier study's weights are never used |
| `patience` | 0 | no early stopping, so costs are predictable |
| `deterministic` | true | on MPS PyTorch only warns where no deterministic kernel exists |
| `cache` | disk | `.npy` files next to the images, built by the pilot's warm-up |
| `overlap_mask` | false | speed of in-training validation on MPS (below) |
| `max_det` | 1000 | the default 300 caps recall on dense images (below) |
| `workers` | 4 | no effect on MPS: Ultralytics uses 0 dataloader workers on MPS and CPU |
| `batch` | 16 | Section 0.2, item 4; also the batch of the re-validation and of the test evaluation |
| `amp` | true | Ultralytics turns AMP off on MPS (recorded as `effective_amp: false`), so training is fp32 |
| `plots`, `val`, `verbose` | false, true, false | |

`overlap_mask`, `max_det` and `cache` may be set **only** in this file. An augmentation profile or a
reference's overrides that tries to set them is refused, so every trial, the references included, trains and
validates with the same values. `batch` and `max_det` must be positive integers.

**Set by the trainer for each trial:**

- `seed` (Section 9).
- `close_mosaic = max(1, epochs // 4)`.
- `split = "val"`.
- The Ultralytics `time=` argument is forbidden, because it re-plans epochs and the learning-rate schedule.

**Ultralytics 8.4.239 defaults that stay in force** (checked in `ultralytics/cfg/default.yaml`):

- `lrf 0.01`, i.e. a linear decay to 1% of `lr0`;
- `warmup_epochs 3`, `warmup_momentum 0.8`; the trainer uses `min(3, epochs - 1)` warm-up epochs, so
  every searched trial (10-30 epochs) warms up for 3 epochs;
- `momentum 0.937`, `weight_decay 0.0005`, `nbs 64`.

**Why `warmup_bias_lr: 0.0`.**

- The default is 0.1 (`cfg/default.yaml:102`). During warm-up the bias learning rate falls from this value
  to `lr0`. Only `optimizer=auto` resets it to 0 (`engine/trainer.py`), so with AdamW the default stays in
  force. The trainer refuses an explicit optimizer with `warmup_bias_lr != 0`, and `check_env.py` reports
  FAIL.
- Measured on `coco8-seg` with yolov8n-seg at 320 px on MPS, seed 0. The pretrained model scores 0.3325
  mask mAP50-95 without training. After 3 epochs it scores 0.000 with the default 0.1 and 0.3326 with 0.0.
- Read this correctly: coco8-seg has one batch per epoch, so the only optimizer step of that 3-epoch run is
  warm-up iteration 0, with weight learning rate 0 and bias learning rate = `warmup_bias_lr`. The 0.3326 is
  therefore the untrained pretrained score. The comparison shows that one bias step at 0.1 destroys the mask
  head; it does not show that training improves the model. (The earlier draft's "0.002 against 0.336"
  should be read the same way.)
- A 1-epoch run has no warm-up at all (`min(3, epochs - 1) = 0`) and takes its first steps at the full
  `lr0`. On coco8-seg that is one AdamW step at 0.001, which gives 0.0074 with either value of
  `warmup_bias_lr` (0.269 with `lr0` 0.0003). The searched trials (10-30 epochs, many batches) are not
  affected. A 1-epoch demonstration on real data would be.
- 0.0 also treats the methods equally: every searched trial, `ref_manual` and `ref_defaults` (where
  `optimizer=auto` sets 0 by itself) warm up the bias the same way.

**Why `overlap_mask: false`.** With the default `true`, Ultralytics merges the instance masks of an image
into one index mask. On MPS the validator's handling of that merged mask (`preprocess_targets` during
training) made the in-training validation of BBBC038v1 take about 82 s per epoch against about 12 s of
training. With `false` it took 2.6 s, with the same accuracy. One-class masks need no overlap merging.
`validate_weights` pins the same value.

**Why `max_det: 1000`.** Ultralytics validates with at most 300 detections per image by default, which
caps recall on images with more objects (BBBC038v1: up to 375 nuclei per training image and 329 per test
image). On BBBC038v1 val, 1000 instead of 300 changed the mask mAP50-95 by +0.0019 and cost about 0.2 s
per validation pass. It is harmless for the cilia frames. `check_env.py` reports FAIL for `max_det` below 400
with a `bbbc038_*` dataset id.

## 6. Augmentation profiles

From `configs/augmentation_profiles.yaml`. Hue and saturation jitter are off everywhere, because the cilia
frames are grayscale. The profiles stay the same if BBBC038v1 is used.

| Profile | Mosaic | Scale | Translate | Brightness (`hsv_v`) | Flips | Other |
|---|---|---|---|---|---|---|
| light | 0 | 0.2 | 0.05 | 0.2 | horizontal 0.5 | - |
| default | 1.0 | 0.5 | 0.1 | 0.4 | horizontal 0.5 | - |
| heavy | 1.0 | 0.7 | 0.2 | 0.5 | horizontal 0.5, vertical 0.5 | rotation 15°, mixup 0.1, copy-paste 0.3 |

## 7. Budget and its rules

`core/budget.py`, `core/runner.py`, `trainers/`, `campaign.py`:

1. **Budget.** B = **2400 GPU-seconds per search** (Section 0.2, item 1). A trial's cost is the
   wall-clock time that the parent process measures from spawning the training subprocess to its exit. That
   covers start-up, dataset checks, training, per-epoch validation, the re-validation of `best.pt` and
   teardown.
2. **Grant = remaining.** Every trial is granted the whole remaining budget.
3. **Soft stop.** At each epoch end the worker stops if `elapsed + mean_epoch + reserve > grant`, where
   `reserve = 1.5 x slowest (validation + checkpoint) time + 10 s`. A soft-stopped trial with at least one
   finished epoch is `truncated` and **is scored**.
4. **Hard kill.** A worker still alive at **grant + 60 s** is killed together with its process tree. The
   status is `timeout`, there is no score, and the time beyond the grant is reported as overrun.
5. **Failed trials are charged** their real time (`failed_oom`, `failed_error`, `timeout`).
6. **Rejections cost no GPU time.** Proposals outside the grid or duplicates of an already trained
   configuration are rejected by the loop and counted. The same holds for LLM proposal failures, i.e. no
   usable action after 2 repairs or 6 turns.
7. **Stopping.** A search ends when:
   - the remaining budget is below `min_trial_seconds`;
   - the searcher stops (an LLM `stop` action, or a baseline that has tried the whole grid);
   - 3 proposal failures happen in a row;
   - 25 rejections have accumulated.
8. **Uncharged time.** LLM time is not charged; calls, tokens and latency are logged separately, including
   those of the final `stop` decision. The GPU guard's wait for Ollama to unload is not charged either.
9. **`min_trial_seconds`** is the pilot's cost estimate for the cheapest configuration (yolov8n-seg, 512
   px, 10 epochs), copied from the output of `scripts/pilot_costs.py` (Section 0.2, item 1). The pilot runs
   one unmeasured warm-up per model first, so no search pays for weight downloads or for building the disk
   cache.
10. **Infrastructure failures.**
    - These are: an Ollama server that cannot be reached or does not answer, during a decision or a
      reflection call; `GPUBusy`; `TrainerBroken` (3 crashed trials in a row); a power loss or crash.
    - After an Ollama server failure the run is marked `llm_server_failure` in its manifest, its
      `search_result.json` is renamed to `search_result.server_failure.json`, and the campaign stops.
    - Such a run is never continued. It is moved to `campaigns/<cid>/_aborted/` with `--restart-run` and
      redone from scratch with the same seeds, and it is logged in Section 14.
    - An invalid reflection reply (the model's own failure) is not an infrastructure failure. It is
      recorded and counted (Section 8) and the search goes on.
    - A run is **never** redone because of its results.
11. **Same settings and code for every run (campaign fingerprint).**
    - The first run of a campaign writes `campaigns/<cid>/campaign_fingerprint.json`: trainer, device,
      `dataset_id`, the data content fingerprint (Section 3.3), the hashes of `fixed_train_args.yaml`,
      `augmentation_profiles.yaml`, `references.yaml` and `results/pilot_costs.json`, seed base, budget,
      `min_trial_seconds`, hard-kill margin, search space version, all LLM settings (including the task
      description), the TPE settings, the git sha and a sha256 of the package code.
    - Every later run of that campaign, search or reference, must match it in every key; otherwise it stops
      with `CampaignMismatch`. The code hash is recomputed for every run, because the training worker
      imports the code afresh for each trial.
    - The real campaign (`campaign_id` of `configs/campaign.yaml`) starts runs only from a committed tree
      without uncommitted or untracked changes (`DirtyTree`; git-ignored files such as `campaigns/` do not
      count). The check runs once per process. So the recorded git sha is the code that ran, and no commit
      may be made between the first run of the campaign and the last reference.
    - Every other campaign id is a development campaign and is exempt from the clean-tree rule.
12. **Batch reductions.** If Ultralytics halves the batch after an out-of-memory error in the first epoch,
    the trial is kept, but `applied_args.effective_batch` records the batch that ran, the campaign prints a
    WARN line, and the manifest counts it (`n_batch_reduced`). The pilot (Section 0.2, item 4) must make
    this impossible in the main campaign; any occurrence is logged in Section 14.

## 8. Methods and their settings

The search methods are the four in `configs/campaign.yaml`:

| Method | Settings |
|---|---|
| `llm_reflection` | `LLMSearcher(reflection=True)`. After each trial a reflection call writes one lesson of at most 280 characters and a self-assessed `hypothesis_supported` (yes/no/unclear, defined below). The memory keeps the last 8 lessons, starts empty and is never shared between searches. |
| `llm_no_reflection` | The same agent without any reflection call. The decision prompts are identical except for the reflection note in the system prompt and the LESSONS block in the state message (a test checks this). |
| `random` | Uniform draws from the untried configurations, seeded with the sampler seed. |
| `tpe` | Optuna 5.1.0 `TPESampler(n_startup_trials=3, multivariate=True, seed=sampler seed)` through ask-and-tell, with one categorical distribution per dimension; failed trials are told as FAIL. A duplicate suggestion is told the earlier outcome and asked again; after 100 in a row an untried configuration is drawn at random. Duplicates and fallbacks are counted. |

**Ablation hygiene.**

- Both variants see the same history table, cost estimates and tools.
- The `hypothesis_supported` label is stored in the trial record for the analysis, but it is never shown to
  the planner, in either variant: it would be a second reflection-only channel.
- The reflection calls also advance the per-call seed counter (Section 9), so after the first reflection
  the decision seeds of the two variants differ.
- `hypothesis_supported` is judged by **direction only**, against the earlier trial that the hypothesis
  names. `yes` means the score moved the stated way by more than 0.005 mAP50-95, `no` means it moved the
  opposite way by more than 0.005, and `unclear` means a difference of at most 0.005, a trial without a
  score, or no named trial or direction. Whether `expected_val_map` was reached does not matter. The
  reflection message shows the score difference to each trial named in the plan, computed by the code.
- A lesson should rest on at least two trials and name them, and it should not contradict an earlier lesson
  unless this trial refutes it.
- A failed reflection (server error, invalid reply or any other exception) never ends the search. It is
  recorded in the transcript (`kind: "reflection"`, `error`) and counted (`n_reflection_failures`, in the
  manifest). Server errors also make the run an infrastructure failure (Section 7, rule 10).

**Shared LLM settings** (`campaign.yaml`, `llm`):

- Model and server: `qwen3.5:9b-q4_K_M` (digest prefix `56671c2ab938`) on Ollama 0.40.21 at
  `http://127.0.0.1:11434`. The client accepts loopback addresses only and ignores proxy settings.
- Task description: the one-sentence description of the dataset in the system prompt
  (`llm.task_description`, cilia text by default). It is refused if empty, longer than 600 characters or
  path-like, and it is part of the campaign fingerprint.
- Decoding: `think: false`, temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5.
- Context and memory use: `num_ctx` 16384; prompt truncation off, at least 2000 tokens of headroom.
  `keep_alive` 0, so the model is unloaded after every call.
- Decisions: at most 6 turns and 2 repairs per decision; 300 s timeout per request.

**The agent's tools and cost model:**

- One decision is a fresh conversation. Each turn is one JSON action whose schema is enforced by Ollama's
  `format`: `check_config`, `get_trial_curve`, `run_trial` or `stop`.
- `run_trial` must carry a hypothesis, an expected effect and `expected_val_map` in [0, 1]. The protocol text
  asks the agent to name the earlier trial it compares with.
- Cost model: `overhead + epochs x seconds_per_epoch(model, imgsz)`. The numbers come from
  `results/pilot_costs.json` and are refined online from the current search's completed and truncated trials
  only. Seconds per epoch are the mean gap between consecutive epoch ends; unseen model x size pairs are
  scaled by the observed/prior ratio.
- `check_config` returns validity, duplication, the estimate, the end-of-run reserve and whether a full run
  fits: `estimate + reserve <= remaining`, with the reserve computed by the worker's own rule (Section 7,
  rule 3).
- Every state message has a COST ESTIMATES section with the same numbers for every model x size x epochs,
  marked "(too long)" where a full run would not fit.
- Random search and TPE are cost-unaware by design.

**References** (`configs/references.yaml`): there is no search, and they run outside every budget, with a
3 h cap per training and seeds 0, 1, 2 (Section 0.2, item 3). They get every fixed training argument of
Section 5; their overrides replace only the keys they name.

- `ref_defaults`: yolov8s-seg, 640 px, 50 epochs, `default` profile, `optimizer=auto` (Ultralytics then
  ignores `lr0` and sets `warmup_bias_lr` to 0 itself).
- `ref_manual`: yolov8s-seg, 640 px, 50 epochs, AdamW, lr0 0.001, `light` profile. This is an approximate
  reconstruction of the earlier study's manual setting (Section 0.2, item 6).

## 9. Seeds, repeats and order

- `seed_base = 1000`.
- The **trial seed** is `seed_base x (repeat + 1) + trial_index`. Trial k of repeat r therefore gets the
  same training seed in every method: 1000, 1001, ... in repeat 0, then 2000, ... and 3000, ...
- The **sampler seed** is `seed_base x (repeat + 1)` and seeds Random, TPE and the LLM. The n-th LLM call
  of a search, decisions and reflections alike, uses `sampler seed + n`.
- Seeds make runs paired, not bit-identical. MPS kernels and the LLM are not fully deterministic.
- There are **R = 3 repeats**, and a new searcher is built for every (method, repeat).
- **Block order** is rotated by one position per repeat, so no method always runs first:

| Repeat | Order |
|---|---|
| 0 | `llm_reflection`, `tpe`, `llm_no_reflection`, `random` |
| 1 | `tpe`, `llm_no_reflection`, `random`, `llm_reflection` |
| 2 | `llm_no_reflection`, `random`, `llm_reflection`, `tpe` |

- The references run after the campaign (`scripts/run_references.py`), under the same campaign fingerprint.

## 10. Selection, freeze and the single test evaluation

**Selection.** Each run selects the argmax of the validation mask mAP50-95 of the re-validated `best.pt`
over its scored trials. Ties go to the higher validation mask mAP50, then fewer GPU-seconds, then the
earlier trial. For a reference, the selection is its single trial. A run without a scored trial has no
selection and is reported as such, never imputed.

**`best.pt` within a trial** is the epoch with the highest Ultralytics fitness, which is box mAP50-95 plus
mask mAP50-95.

**Re-validation (the trial's score).** The worker runs Ultralytics' trainer with its final validation pass
removed (only the two checkpoint-stripping steps of `final_eval` remain). It then validates `best.pt` once
with `trainers.validate.validate_weights` on the validation split:

- at the trial's `imgsz`, on the training device, with `batch` and `max_det` from
  `configs/fixed_train_args.yaml` (never from a reference's overrides);
- in FP32 (`quantize=None`), with `overlap_mask=False` and `rect=True`, and without plots, JSON or text
  outputs.

Ultralytics' own pass was dropped because on a CUDA machine with AMP it would validate in FP16 with twice
the batch, unlike the test evaluation, and because it would be a second paid validation. The in-training
curve can differ slightly from the re-validated score (`best.pt` stores FP16 EMA weights; batch and
padding differ). This is expected.

**Freeze.** `scripts/freeze_selections.py --campaign campaigns/main_v1 --tag`:

- refuses unless the campaign is complete: every planned run (methods x repeats, references x seeds)
  exists with manifest status `complete`, all runs share the campaign fingerprint, and the real campaign
  used the Ultralytics trainer. `--allow-missing` is refused for the main campaign id;
- writes `results/main_v1/selections.json`, with the selection, config and sha256 of the weights of each
  of the 18 runs, after checking every weights file against its recorded hash;
- with `--tag`, requires a clean git tree and no existing `selections-frozen` tag, then prints the
  `git add` / `git commit` / `git tag -a selections-frozen` commands. The students run these commands
  themselves.

**Test evaluation, exactly once.** `scripts/evaluate_test.py --campaign campaigns/main_v1` refuses to run
unless all of the following hold:

- the tag exists and stores the current `selections.json`;
- `configs/fixed_train_args.yaml` is the file the campaign ran with, and the campaign fingerprint is the one
  `selections.json` was frozen with;
- every weights file still has its frozen hash.

It then evaluates every selection with **the same call as the re-validation**, `validate_weights`, with
`split="test"` on `data_test.yaml`, at the trial's `imgsz`, with `batch` and `max_det` from
`fixed_train_args.yaml`, on the training device. Every row records the hashes of the test yaml and of the
test images and labels.

- An existing `test_results.jsonl` that holds every selection is final.
- After an interruption, running the same command again adds only the missing rows (`resumed: true`), and
  only if the selections, the test set and the evaluation arguments are unchanged.
- `--force` is allowed only to recover from a broken evaluation. It keeps the old file as
  `test_results.<UTC stamp>.jsonl`, marks every new row `forced: true`, and is recorded in Section 14.

**No retraining.** The selected model is not retrained on train and validation together.

**Isolation.**

- `TrialRecord` has no test field, and nothing a searcher sees contains test information.
- `CILIA_TEST_YAML` is set only for this step.

## 11. Metrics

- **Primary:** the test mask mAP50-95 of the selected model, computed by `validate_weights`, the same code
  and arguments as the validation score.
- **Secondary:**
  - test mask mAP50;
  - the selected validation mask mAP50-95;
  - the any-time curve: best validation score so far against cumulative charged GPU-seconds;
  - trials, scored, failed, truncated, rejections, proposal failures; runs with zero trials count as runs;
  - GPU-seconds used and overrun;
  - LLM calls, tokens and latency (including the stop decision); wall-clock time.
- **Decision quality** (`analysis/decision_quality.py`):
  - decisions, invalid actions per decision, repairs per decision, proposal failures, duplicate attempts;
  - the share of decisions that used `check_config`;
  - prediction MAE and Spearman's rho over **completed** LLM trials (truncated trials are reported
    separately, because their schedule did not finish);
  - `hypothesis_supported` counts (self-assessed, so not evidence);
  - reflection failures (`llm_reflection`), TPE duplicate suggestions and fallbacks, batch reductions;
  - truncated and failed fractions and budget utilisation, for all methods.
- **Diagnostics only:** mask precision and recall, box mAP50-95.

## 12. Analysis plan

1. For each method, report the mean ± sample SD over the 3 repeats, together with the three values
   (`results/main_v1/tables/summary_paper.csv`, `runs.csv`).
2. Report the paired differences of Section 2 for each repeat, with their mean, min and max, and the
   number of repeats in which the method is ahead (`paired_summary.csv`). The H2 difference (LLM+R minus
   LLM-R) is computed from `runs.csv`, because the generated paired tables use only `random` and `tpe` as
   baselines.
3. Plot any-time curves as step functions on a 10 s grid. A method's mean curve starts only where all three
   repeats have a score. Plot validation against test per run.
4. Report decision quality descriptively (RQ3, E1-E5).
5. Report the references separately: they are context, not budget-matched.
6. **Decision trace.** The paper shows one `llm_reflection` trace chosen by a rule fixed here (Section 0.2,
   item 5), for example "the repeat whose selected validation score is the median of the three". It
   illustrates the mechanism and is not evidence.
7. **Excluded from all reports:**
   - mock or scripted runs (`campaigns/main_v1_<trainer>_<hash>/`, `viva_*`) and every other development
     campaign id;
   - runs moved to `_aborted/` and runs marked `llm_server_failure`;
   - BBBC038v1 runs, unless it is the main dataset (Section 0.2, item 2);
   - any synthetic number.

## 13. Threats to validity

- **Small R.** Three repeats allow only descriptive comparisons, and a consistent sign over three pairs can
  still happen by chance.
- **A single dataset and test set**, with labels drawn by hand. Results do not generalise to other data,
  budgets or machines.
- **One machine.** All costs are wall-clock seconds on one Apple M4 Pro with MPS in fp32. Another GPU would
  change the costs and therefore what fits into the budget.
- **The synthetic MockTrainer** is used only for development and tests. Its scores come from a formula and
  are never reported.
- **`best.pt` uses Ultralytics fitness** (box + mask mAP50-95), not mask mAP50-95 alone, so the checkpoint
  chosen within a trial need not be the best under our metric.
- **No retraining on train+val.** This applies equally to all methods, but it does not give the strongest
  final model.
- **The LLM is cost-aware and the baselines are not.** The agent has a cost estimate, learning curves and
  a description of the trainer; TPE sees only configuration-score pairs. An advantage of the agent mixes
  LLM reasoning with access to more information, and a cost-aware multi-fidelity baseline would be stronger.
- **One LLM** (9B, 4-bit), one prompt and fixed sampling settings. It may also know typical YOLO settings
  from pre-training, so an early lead can come from priors rather than from feedback.
- **Uncharged LLM time.** On one machine it adds to the elapsed time; it is reported.
- **Truncated trials are scored** although their learning-rate schedule did not finish.
- **References:** `ref_manual` is an approximate reconstruction, and both references run outside the budget
  for 50 epochs.
- **Wall-clock costs include noise** from data loading, the operating system and the thermal state of a
  laptop. Rotating the block order spreads slow drift but not random noise.
- **Self-assessed labels.** Lessons and `hypothesis_supported` are the LLM's own judgement and can be
  wrong.
- **Pinned Ultralytics internals.** The worker relies on internals of Ultralytics 8.4.239 (the final
  validation pass it removes, the callback order); they were checked for this version only.

## 14. Deviations log

Record every change after the `protocol-v1` tag: config edits, restarted or aborted runs, forced test
evaluations, a changed machine, and so on. Deviations from the course proposal of 24 October are discussed
in the paper; this log covers deviations from protocol-v1.

| Date (UTC) | What changed | Why | Runs affected | Decided by |
|---|---|---|---|---|
| 2026-12-18 | The status line of this file still read "DRAFT" when `protocol-v1` was tagged. | Oversight. The annotated tag `protocol-v1` is what makes the protocol binding. | None. | D. Gökduman |
| 2026-12-18 | Section 7 item 11 describes a fingerprint with the git sha and "no commit" during the campaign. Since commit `fbbd416` (before the tag), the fingerprint pins `code_sha256` of `src/cilia_agent/**/*.py` plus the config, pilot and data hashes; the git sha is recorded as information only, and every run script still requires a clean tree when it starts. | So that paper and documentation commits cannot stop a run, while any code change still does. | None. `git diff --stat protocol-v1 HEAD -- src configs scripts tests results/pilot_costs.json` was empty for all 18 runs. | D. Gökduman |
| 2026-12-18 | One documentation/paper-only commit (`5fd280e`) was made during the campaign. | Paper drafting. | None (code hash unchanged; the tree was clean when each run script started). | D. Gökduman |
| 2026-12-18 | The near-duplicate check (`prepare_data.py dedup`) ran after the last reference and before the freeze; its counts were added to `results/data_summary.json`. | Section 3 promises these counts; running it earlier would have dirtied the tree during the campaign. | None. | D. Gökduman |
| 2026-12-18 | **Declared before any test evaluation.** The check found no validation frame within Hamming distance 4 of a training frame (20 within 8), but 20 of the 200 test frames are within 4 of a training frame (12 at distance 0), all from 2 of the 7 test recordings (16 of 36 and 4 of 44 frames). The primary analysis is unchanged: the full test set as registered. Added a **sensitivity analysis**: the same frozen selections are evaluated once on the 120 test frames of the 5 test recordings without such near-copies (`results/sensitivity_clean_test/main_v1/`, a copy of `selections.json` frozen under the same tag). It is reported next to the primary result and labelled as a sensitivity analysis. | A split by recording does not rule out the same scene appearing under two recording names. Near-copies make the test score optimistic for all methods; the subset shows whether the ranking depends on them. | None of the 18 runs; 18 additional test evaluations on the subset. | D. Gökduman |
| 2026-12-18 | Reading of the references (clarification, declared before the test evaluation): both references train for 50 epochs, outside the searchable grid {10, 20, 30}. If a reference beats the searches, this is read as "the budget is better spent on one longer run of a sensible configuration", a limitation of the shared grid, not as an effect of default settings alone. | Avoids a post hoc reading of the references. | None. | D. Gökduman |
| 2026-12-19 | **Clarification, recorded after the test evaluation: the earlier study's external set and the `ref_manual` settings.** (1) Sections 0.2 (item 2) and 3.1 say that the external test set of the earlier study is not labelled or "turned out to be unlabelled". This described the copy of that set available to us when the protocol was fixed; that copy had no labels. T. Z. Aykut has since reported that the earlier study annotated the set separately: 245 frames, 5 from each of 49 videos, 492 instances, 5 background frames. A recovered archive holds 245 YOLO label files with matching counts; their pairing with the original images is unverified. (2) The earlier study's final log of an existing model on that set gives mask precision 0.836, recall 0.742, mAP50 0.723 and mAP50-95 0.232 (F1 about 0.786), and box 0.839, 0.744, 0.742 and 0.317. The 0.317 quoted for the earlier study is therefore a box mAP50-95. These scores come from another frame set and are kept out of the method ranking. (3) The training arguments stored in `best_99.pt`, a checkpoint from the earlier study (sha256 `40c1061f7ccbc2b2c12ca5dae3eb57d824230e22856c0ed5bf25ccb774fd2357`, Ultralytics 8.3.15; which reported run it belongs to is not verified), were read with a non-executing unpickler: YOLOv8s-seg (COCO-pretrained), 640 px, batch 16, AdamW, 100 epochs with patience 20, lr0 0.01, lrf 0.001, `warmup_bias_lr` 0.1, mosaic 0, mixup 0, copy-paste 0, hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, translate 0.1, scale 0.5, fliplr 0.5, seed 0. `ref_manual` as it ran (Section 8) matches the model, input size, optimizer, batch and mosaic/mixup off. It differs in epochs (50), lr0 (0.001), lrf (0.01, the 8.4.239 default), `warmup_bias_lr` (0.0), hue and saturation jitter (off), milder hsv_v, translate and scale (0.2, 0.05, 0.2), no early stopping, `overlap_mask` (false) and the Ultralytics version (8.4.239). It stays an approximate reconstruction; Section 0.2, item 6 could only apply before the runs. The checkpoint also stores training-time validation metrics whose split is unverified; they are not reported. (4) The labels of this study are the manual polygons of the Supervisely export (Section 0.2, item 2). Exports in COCO format from January 2026 contain model predictions and were not used. The test split, the frozen selections and all results are unchanged. | To correct the record. Our reason for the held-out recordings, that no verified, image-paired labels of the external set were available to us when the protocol was fixed, is still to be confirmed by T. Z. Aykut. | None. No run, selection or test result changes, and nothing was evaluated on the 245 frames. | D. Gökduman (facts reported by T. Z. Aykut) |
| 2026-12-20 | Commit ids changed: the history was re-split by file ownership (the bundled commits of 2026-12-18 were divided per owner) and re-attributed; dates and all code, configuration, split, result and protocol files at every commit point, including all three tags, are unchanged (verified file by file); documentation wording and the rebuilt paper PDF differ. Old to new ids cited in this log and elsewhere: `fbbd416` to `b5a462e`; `5fd280e` to `0bb82de` + `8be61aa`; `cc54f09` (tag `protocol-v1`) to `901f1ec`; `693d75e` (tag `selections-frozen`) to `9f88fd9`; `f3bef68` (tag `results-v1`) to `02248f6`. | Authorship to reflect the division of work in the project plan. | None (no code, configuration, split or result changed). | T. Z. Aykut and D. Gökduman |
| 2026-12-21 | Commit ids changed again: every PDF file (`paper/main.pdf`, `paper/figures/fig1_architecture.pdf` and the PDF copies of F1-F5 in `results/main_v1/figures/`) was removed from the whole history, and PDFs are no longer kept in the repository (`.gitignore`). All other files at every commit, all authors, dates and messages, and all three tags are unchanged (verified file by file); the PNG copies of F1-F5 stay, and the paper now includes F1 and F2 from them when no locally built PDF exists. Old to new ids cited in this log and elsewhere: `901f1ec` (tag `protocol-v1`) to `d3372ed`; `9f88fd9` (tag `selections-frozen`) to `2cb8324`; `02248f6` (tag `results-v1`) to `9074802`; `b5a462e` to `bbbb541`; `0bb82de` to `363cca2`; `8be61aa` to `b46250d`; `e778ddf` to `31424d5`; `4d28284` to `6b83421`; `5383551` to `a570a2b`; `95b5eb2` to `e9c49a9`; `b707476` to `9dbf076`. | Keep built PDFs out of the repository. | None (no code, configuration, split, result or protocol rule changed). | D. Gökduman |
