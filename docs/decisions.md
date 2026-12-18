# Design decisions

This is a short ADR-style list. Each entry gives the decision, the reason, and what it costs. The binding
experimental rules are in [PROTOCOL.md](PROTOCOL.md).

### D1. Local LLM via Ollama instead of a hosted API
- **Decision.** `qwen3.5:9b-q4_K_M` is served by a local Ollama 0.40.21 on loopback. The digest
  (`56671c2ab938`) is checked before every LLM search, and thinking is switched off. The client refuses any
  non-loopback `base_url` and ignores proxy settings (`trust_env=False`).
- **Why.**
  - Nothing about the medical data leaves the machine. The LLM only sees numbers and code-written text,
    but a local model removes the question entirely. Ignoring proxies keeps a configured proxy from
    carrying a prompt off the machine.
  - Fixed weights and a pinned server make runs repeatable; a hosted model can change without notice.
  - There are no fees and no rate limits.
- **Cost.** A 9B 4-bit model is weaker than frontier models, each call takes 6-13 s, and the results say
  nothing about larger models.

### D2. JSON action schema with constrained decoding instead of native tool calling
- **Decision.** Every model turn is one JSON object with seven keys, passed as the Ollama `format`
  schema: `reasoning`, `action`, `config`, `trial_id`, `hypothesis`, `expected_effect` and
  `expected_val_map`. The actions are `check_config`, `get_trial_curve`, `run_trial` and `stop`.
- **Why.**
  - With a schema, decoding is grammar-constrained. Checked live on Ollama 0.40.21: enum values (the grid)
    and string `maxLength` are enforced, so syntactically invalid actions cannot occur.
  - Native tool calling was not usable in this Ollama version: its arguments are not schema-constrained,
    and combining tools with `format` returned no tool calls (development finding; see the paper's Method
    section).
- **Cost.** Numeric ranges and rules across fields are not enforced by the grammar, so the guardrails
  re-check every action and allow at most 2 repairs.

### D3. A single shared search loop for all methods
- **Decision.** `core.runner.run_search` is the only search loop. Every searcher implements just
  `propose` and `observe`.
- **Why.** Fairness by construction. The loop owns validation, duplicate rejection, the trainer, the
  ledger, the seeds and the selection, so no method can bend the rules, and the comparison differs only in
  how the next configuration is chosen.
- **Cost.** Searchers cannot use features outside the protocol, such as asynchronous trials or
  early-stopping schedulers.

### D4. `grant = remaining` with a soft stop and a hard kill
- **Decision.** Each trial may use the whole remaining budget.
  - The worker soft-stops at an epoch end when the next epoch plus a reserve for the final validation would
    not fit.
  - A trial still alive at grant + 60 s is killed together with its process tree.
- **Why.**
  - Any configuration can be tried at any time, and planning the budget is part of each method's skill.
  - The Ultralytics `time=` argument was rejected because it re-plans epochs and the learning-rate
    schedule.
  - A fixed per-trial grant would favour cheap configurations.
- **Cost.** Truncated trials are scored although their schedule did not finish, and the cost-unaware
  baselines pay for this more often than the agent (see the threats to validity in PROTOCOL.md).

### D5. Select on validation mask mAP50-95 of the re-validated `best.pt`
- **Decision.** The selection metric is the mask mAP50-95 of one re-validation of `best.pt` on the
  validation split by `validate_weights` (D15). Ties are broken by mask mAP50, then lower cost, then the
  earlier trial.
- **Why.** It is the task metric. Box mAP or the Ultralytics fitness would reward the detection head, and
  the test set may not be used for selection.
- **Cost.** Within a trial, Ultralytics still picks `best.pt` by its fitness (box + mask), so the chosen
  checkpoint need not be the best by mask alone.

### D6. No `test` key in the training data yaml
- **Decision.** `data.yaml` has train and val only. `data_test.yaml` is used only by `evaluate_test.py`,
  after the git tag `selections-frozen`.
- **Why.** Ultralytics raises an error for `split="test"` when the key is absent, so test leakage fails
  loudly. The trainer also refuses a training yaml with a test key and pins `split="val"`, and
  `TrialRecord` has no test field.
- **Cost.** Two yaml files and an extra environment variable (`CILIA_TEST_YAML`).

### D7. Group the train/val split by source video
- **Decision.** Whole videos go to either train or validation, seeded and targeting 20% validation frames.
  Frames whose video cannot be identified are an error.
- **Why.** Neighbouring frames of a video are nearly identical. A frame-level split would inflate exactly
  the validation score that every method maximises, and it would reward overfitting to validation.
- **Cost.** With few videos the validation fraction is coarse and the split is less balanced.

### D8. `keep_alive: 0` and a GPU guard
- **Decision.** Ollama unloads the model after every call. Before each trial a guard waits until
  `/api/ps` is empty; after 5 s it asks Ollama to unload, and after 60 s it stops with `GPUBusy`.
- **Why.** On the Mac the LLM (6.6 GB) and YOLO share the unified memory and the GPU. A loaded model would
  compete with training for GPU time and memory and inflate the charged GPU-seconds, i.e. change the
  experiment silently. The wait happens before the trial's clock starts.
- **Cost.** Each call pays about 1-1.6 s to reload the model. This is LLM time and is not charged to the
  budget.

### D9. Reflection memory per search only, with a fresh conversation per decision
- **Decision.** Every decision starts a new conversation (system prompt and state). Only
  `llm_reflection` keeps lessons: at most 8 lessons of at most 280 characters each, starting empty in
  every search. The reflection's `hypothesis_supported` label is stored for the analysis but not shown in
  the history table of either variant.
- **Why.** This makes the ablation clean. Both variants see the same numeric history, cost estimates and
  tools, and the lessons are the only extra channel; showing the label would add a second one. Lessons
  never carry over between repeats or methods, so repeats stay independent.
- **Cost.** The agent cannot build knowledge across searches, and a wrong lesson persists until newer
  lessons push it out. The reflection calls also use seeds, so the decision seeds of the two variants
  differ after the first reflection.

### D10. A synthetic MockTrainer and a scripted LLM for development
- **Decision.** `MockTrainer` returns instant synthetic scores and costs from a fixed formula.
  `FakeLLMClient` with the scripted policy stands in for Ollama.
- **Why.** The whole pipeline (loop, budget, resume, freeze, figures) can be tested in seconds, without a
  GPU, an LLM or patient data. It also powers the `--fake-llm` viva demo.
- **Cost.** Mock numbers mean nothing. Runs with a mock trainer or a scripted LLM get their own campaign
  id, `main_v1_<trainer>_<hash>`, and are never reported.

### D11. Fixed optimiser AdamW with `warmup_bias_lr: 0.0`
- **Decision.** `optimizer: AdamW` and `warmup_bias_lr: 0.0` in `fixed_train_args.yaml`. Only
  `ref_defaults` uses `optimizer=auto`. The trainer refuses an explicit optimizer with any other
  `warmup_bias_lr`.
- **Why.** With `optimizer=auto`, Ultralytics ignores `lr0`, which would make a searched dimension
  meaningless (checked in `engine/trainer.py`). With an explicit optimizer, Ultralytics keeps its default
  bias warm-up from 0.1, and a single bias step at 0.1 destroys the pretrained mask head (PROTOCOL.md,
  Section 5). Only `optimizer=auto` resets it to 0, so 0.0 also gives `ref_defaults` and every other trial
  the same warm-up.
- **Cost.** The space does not include optimiser choice.

### D12. Three repeats, descriptive statistics only
- **Decision.** R = 3, with paired seeds and a rotated block order. The analysis uses means ± SD and
  per-repeat paired differences, with no p-values.
- **Why.** The budget allows about one night of GPU time for the searches. With three pairs no exact test
  can reach a useful significance level, so claiming significance would be misleading.
- **Cost.** Small effects cannot be distinguished from noise.

### D13. AGPL-3.0 licence
- **Decision.** The repository is licensed under AGPL-3.0.
- **Why.** The trainer imports Ultralytics YOLOv8, which is AGPL-3.0. Publishing the code under the same
  licence is the simplest compliant choice, and it keeps the project open.
- **Cost.** Derived works must also be AGPL-3.0, including network use.

### D14. One experiment machine: the Mac (decided 2026-12-18)
- **Decision.** Everything runs on the Apple M4 Pro with 48 GB unified memory, on MPS (`device: "mps"`).
  The Windows PC with an RTX 5070 is dropped. The code stays cross-platform where that is cheap.
- **Why.** One machine gives one set of costs for the pilot, the campaign, the references and the test
  evaluation, and the patient data stay on a single computer.
- **Cost.** MPS is likely slower than the RTX 5070 the search space was sized for, trains in fp32 only and
  is not bit-reproducible. The grid, the budget, `min_trial_seconds` and the reference epochs must be
  re-calibrated from the pilot (PROTOCOL.md, Section 0.2).

### D15. One validation function for the selection score and the test
- **Decision.** `trainers.validate.validate_weights` is the only validation call for results. The worker
  runs Ultralytics' trainer with its final validation pass removed and re-validates `best.pt` with
  `validate_weights(split="val")`; the test evaluation calls `validate_weights(split="test")`. Both use FP32,
  `overlap_mask=False`, `rect=True`, and `batch` and `max_det` from `fixed_train_args.yaml`.
- **Why.** Selection and test numbers then come from identical code and arguments. Ultralytics' own final
  pass would use the training validator, which on CUDA with AMP runs in FP16 with twice the batch, and it
  would be a second paid validation of the same weights.
- **Cost.** The worker copies the two checkpoint-stripping steps of Ultralytics 8.4.239's `final_eval`,
  which must be re-checked before any upgrade. The in-training curve and the re-validated score can differ
  slightly.

### D16. `overlap_mask: false` and `max_det: 1000`, fixed for every trial
- **Decision.** Both are set in `fixed_train_args.yaml` only; profiles and reference overrides may not set
  them (nor `cache`).
- **Why.** On MPS the default `overlap_mask: true` made in-training validation about 30 times slower (82 s
  against 2.6 s per epoch on BBBC038v1) with the same accuracy. The default `max_det` of 300 caps recall on
  images with more objects (BBBC038v1 has up to 375 per image); 1000 cost about 0.2 s per pass.
- **Cost.** The settings differ from the Ultralytics defaults, so numbers are not directly comparable with
  runs that used the defaults.

### D17. Campaign fingerprint and clean-tree rule
- **Decision.** The first run of a campaign writes `campaign_fingerprint.json` (settings, data content
  hash, config and pilot hashes, LLM settings, code hash; the git sha is information only). Every later run must match it, and the
  real campaign id starts runs only from a committed, clean tree.
- **Why.** All 18 runs then provably ran under identical settings, data and code, and the recorded code hash
  is the code that ran. Without the rule, an overnight edit or a resumed run with other settings could mix
  silently into the results.
- **Cost.** No commit is possible between the first run and the last reference, and a code edit stops the
  next run. Development work during the campaign needs a separate clone. The repository needs a first
  commit before `main_v1` can start.

### D18. Cilia frames as the main dataset, BBBC038v1 as public backup and demo
- **Decision.** The main campaign uses the private cilia frames (`dataset_id: cilia_v1`). BBBC038v1
  (`bbbc038_v1`, CC0) is the backup if the labels are not ready in time, and the dataset of the viva demo.
  The dataset sentence of the agent's system prompt is a setting (`llm.task_description`).
- **Why.** The research question is about the cilia task. A public set lets the pipeline be developed,
  timed and shown without patient data on screen.
- **Cost.** Two converters and a dataset switch that touches `dataset_id`, the task description, the pilot
  and the paper. The viva demo script has no option for the task sentence yet, so with BBBC038 the agent is
  told about cilia.

### D19. Isolated, offline Ultralytics
- **Decision.** Every process calls `isolate_ultralytics()` before importing Ultralytics: a private
  settings file under `~/.cache/cilia-agent/`, `YOLO_OFFLINE=1`, analytics and platform uploads off, and
  weights, datasets and runs outside the repository.
- **Why.** No network checks or pip updates inside a measured trial, no run data sent anywhere, no
  downloads or outputs inside the git tree, and the user's global Ultralytics settings stay untouched.
- **Cost.** Pretrained weights live in a separate cache, and if a process imported Ultralytics before the
  call, the call raises a `RuntimeError` instead of running with the global settings.
