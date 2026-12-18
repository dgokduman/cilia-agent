# Viva preparation

Internal notes for the oral exam of the DSAI 582 project (Tarık Ziya Aykut, Doğukan Gökduman). The protocol
is in [PROTOCOL.md](PROTOCOL.md), the design decisions D1-D19 are in [decisions.md](decisions.md), and the
setup and run times are in [../ENVIRONMENT.md](../ENVIRONMENT.md). Every number here comes from those files,
`configs/` and `results/`. Results are `<fill in>` until the single test evaluation has run.

Line numbers refer to tag `protocol-v1` (commit `cc54f09`). The code must not change before the test
evaluation, so the numbers stay valid. Paths in the code tour are relative to `src/cilia_agent/`.

---

## (a) 60-second pitch

About 140 words, a little over one minute at 130 words per minute.

> Cilia are hair-like structures on airway cells, and segmenting them in microscopy video by hand is slow.
> An earlier study tuned YOLO models for this task by hand. We ask whether an LLM agent that plans every
> training run with an explicit hypothesis selects better models than random search and TPE under the same
> GPU budget, and whether written reflections help. All four methods run through one shared loop, with the
> same trainer, paired seeds, 2400 GPU-seconds per search and one selection rule. The agent is a local
> 9-billion-parameter Qwen model that sees only numbers and text it wrote itself, never images. We tagged
> the protocol in git before the first run, ran three repeats on one Mac, froze the selected models by hash
> and evaluated the held-out test recordings once. With three repeats we report effect sizes, not
> significance.

---

## (b) Code tour

What each file does, why it exists, and where its key functions are. Read `core/runner.py` first: everything
else plugs into it.

### core/

- **`core/runner.py`**: **the** search loop, the same for every method. Fairness is enforced here and not
  inside the searchers (D3).
  `trial_seed` 19 (paired seeds `1000*(r+1)+k`), `sampler_seed` 24, `select_best` 32 (argmax val mask
  mAP50-95; ties: mAP50, then fewer GPU-s, then the earlier trial), `run_search` 55. Inside the loop
  (79-160): rejection limit 80, `propose` 86, `ProposalFailed` handling 87-97 (no GPU charged), stop 98-104,
  `space.validate` 107, duplicate rejection 108-119, `grant` 122, seed 123, `trainer.run_trial` 124,
  `ledger.charge` 125, `observe` 144. `run_fixed` 189 runs the references, outside any budget.
- **`core/budget.py`**: the GPU-seconds ledger. It turns the budget rules into code so that no searcher can
  bend them.
  `BudgetLedger` 14, `can_start` 50 (remaining >= `min_trial`), `grant` 53 (the whole remaining budget),
  `charge` 58 (failed trials too; records the overrun, 65), `record_rejection` 78, `add_llm` 82 (LLM usage
  is logged but never charged), `snapshot` 85 (the read-only view a searcher gets).
- **`core/space.py`**: the 108-cell grid that all methods share. One validator gives the same defensive layer
  for every method, and its error messages are written so that an LLM can read and fix them.
  `DIM_ORDER` 18, `SearchSpace` 22, `from_yaml` 26, `version` 35 (grid hash, part of the fingerprint),
  `validate` 46 (never raises), `_match` 71, `all_configs` 93, `describe` 97 (the text for the prompt).
- **`core/types.py`**: the interface contract (pydantic). Two properties are enforced by the type system:
  there is no test field anywhere, and no score exists without a scored status.
  `TrialStatus` 24, `SCORED` 32, `TrialConfig` 35 (`key` 46), `Plan` 55 (hypothesis, expected effect,
  `expected_val_map`), `LLMUsage` 65, `Proposal` 78, `Feedback` 86, `EpochPoint` 94, `TrainResult` 103
  (`_no_fabricated_scores` 121), `TrialRecord` 136 (`extra="forbid"` 139), `BudgetSnapshot` 166,
  `SearchResult` 177.

### agent/

- **`agent/llm_searcher.py`**: the LLM agent as a `Searcher`. One `propose` call is one decision: a fresh
  conversation of at most 6 turns. `observe` makes the reflection call in `llm_reflection` only.
  `LLMSearcher` 52, `__init__` 53 (a lesson memory only if `reflection`, 79), `_chat` 96 (per-call seed
  `seed + n`, 99; every call is written to the transcript), `propose` 120 (state message 126-133, turn loop
  139-176, repair path 149-158, `stop` 160, `run_trial` 164, tools 170-176, `max_turns` 178),
  `on_rejected` 180, `observe` 184 (the ablation returns at once, 185-186; a failed reflection never ends
  the search, 196-203), `dump_transcript` 208.
- **`agent/prompts.py`**: all text the LLM sees. It is deterministic and contains no paths. The two variants
  differ only in `REFLECTION_NOTE` and the LESSONS block.
  `DEFAULT_TASK_DESCRIPTION` 34, `clean_task_description` 52 (refuses empty, over-long or path-like text;
  the regex is at 46), `FIXED_SETTINGS` 83, `BUDGET_RULES` 93, `REFLECTION_NOTE` 105, `_protocol` 112 (the
  action rules), `system_prompt` 137, `HISTORY_HEADER` 160 (deliberately without a "supported" column),
  `history_table` 166, `cost_section` 220, `state_message` 249 (LESSONS only when `lessons` is not None,
  269), `repair_message` 284, `SUPPORT_THRESHOLD` 308 (0.005), `named_trials` 313, `comparison_section` 326,
  `reflection_instructions` 342, `reflection_message` 357.
- **`agent/actions.py`**: the JSON action schema for Ollama's constrained decoding, plus a strict parser that
  re-checks everything the grammar cannot enforce (D2).
  `ACTIONS` 30, `MAX_CHARS` 32, `Action` 36, `_enum` 50 (grid values become enums), `config_schema` 59,
  `action_schema` 68 (7 required keys; reasoning comes first), `reflection_schema` 87, `load_json_object`
  101, `parse_action` 113 (`run_trial` checks 143-171; `expected_val_map` in [0, 1] 158-163, because
  numeric ranges are not enforced by the grammar), `parse_reflection` 174.
- **`agent/tools.py`**: the two read-only tools, which cost no GPU time, and the LLM-facing trial ids
  `t00, t01, ...` (they hide the method name, i.e. which variant the model is).
  `llm_trial_id` 23, `duplicate_of` 34, `check_config` 43 (the loop's own validity and duplicate rule, the
  cost estimate, the reserve, `fits`), `cost_overview` 81 (the COST ESTIMATES table), `get_trial_curve` 99
  (at most 30 points, 105-107).
- **`agent/llm_client.py`**: a raw-httpx client for a **local** Ollama, plus `FakeLLMClient` for tests. It
  controls the exact request body and the failure handling.
  `LLMError` 46, `_is_loopback` 64, `OllamaClient` 75 (refuses a non-loopback URL, 96-101), `_request` 112
  (`trust_env=False`, i.e. no proxies, 120; transport errors retried twice, 118-130; a read timeout is not
  retried), `chat` 139 (`format`=schema, `keep_alive` 0, `truncate`/`shift` off, 140-150; refuses an
  unfinished generation, 154, and a prompt within 2000 tokens of `num_ctx`, 156), `verify_model` 173
  (digest check 184), `loaded_models` 199 and `unload` 204 (used by the GPU guard), `FakeLLMClient` 213.
- **`agent/cost_model.py`**: `cost = overhead + epochs * s_per_epoch(model, imgsz)`. Priors come from
  `results/pilot_costs.json`, refined online from the current search's scored trials only. It is a tool of
  the agent only; the baselines are cost-unaware by design.
  `trial_seconds_per_epoch` 65, `trial_validation_seconds` 78, `CostModel` 87, `from_pilot` 102,
  `per_epoch` 127 ("this search", "scaled" or prior, 131-136), `estimate` 138, `soft_stop_reserve` 148
  (imports the worker's own `revalidation_reserve`, line 46, so the two cannot drift apart), `fits` 152.
- **`agent/memory.py`**: the lesson memory, the reflection variant's only extra channel. At most 8 lessons of
  at most 280 characters, one fresh memory per search.
  `LessonMemory` 12, `add` 20 (truncates, 23-24; keeps the last N, 26), `render` 36.

### searchers/

- **`searchers/tpe.py`**: Optuna 5.1.0 TPE through ask-and-tell, one categorical distribution per dimension.
  It answers duplicate suggestions from the history, so the loop never sees them and they cost no GPU time.
  `TPESearcher` 34, `max_duplicate_asks` 36 (100), `__init__` 38 (`TPESampler(seed, n_startup_trials=3,
  multivariate=True)`, 50), `propose` 58 (duplicate loop 66-72, seeded fallback 74-77), `observe` 79,
  `on_rejected` 85, `_tell` 100 (a failed trial is told FAIL, 102-103).
- **`searchers/random_search.py`**: uniform sampling **without** replacement from the untried
  configurations, so random search never wastes a trial on a duplicate.
  `RandomSearcher` 18, `propose` 27 (28-32), `observe` 34.

### trainers/

- **`trainers/ultralytics_trainer.py`**: the parent side of a real trial. It builds the training arguments,
  spawns one worker subprocess, measures spawn-to-exit wall time (the charged cost) and hard-kills at grant
  + 60 s.
  `PROTECTED_KEYS` 34 (`time`, `split` and other keys nobody may override), `FIXED_ONLY_KEYS` 54
  (`overlap_mask`, `max_det`, `cache`), `load_fixed_args` 59, `check_warmup_bias_lr` 74, `close_mosaic_epochs`
  86, `build_train_kwargs` 91 (merge order 103; `split="val"` pinned, 136), `kill_process_tree` 155,
  `wait_for_exit` 167, `UltralyticsTrainer` 225 (refuses a data yaml with a `test` key, 240-243),
  `validation_kwargs` 276, `run_trial` 303 (deadline 319, clock 324, `Popen` 335, hard kill 344-346,
  `gpu_seconds` 350, TIMEOUT 368-369, no result file -> FAILED_ERROR 371-372).
- **`trainers/_train_worker.py`**: the training subprocess. It holds the soft-stop callback, runs
  Ultralytics' trainer without its final validation, and re-validates `best.pt` with `validate_weights`.
  `RESERVE_FACTOR` / `RESERVE_MARGIN_SECONDS` 58-59 (1.5, 10 s), `classify_exception` 83 (OOM or error;
  reports type names only), `final_status` 92 (completed / truncated / no score), `revalidation_reserve`
  101, `should_soft_stop` 106, `BudgetGuard` 113 (`on_fit_epoch_end` 145; soft stop 162-164),
  `trainer_without_final_validation` 199, `train` 227 (`isolate_ultralytics` 229, callbacks 233-234,
  `validate_weights` 243 = the selection score), `main` 266 (exception path 275-284).
- **`trainers/validate.py`**: **the** validation call, used for the selection score (split `val`) and once
  for the test (split `test`) with identical arguments (D15).
  `validation_kwargs` 36 (`overlap_mask=False` 59, `quantize=None` i.e. FP32 60, `rect=True` 61),
  `validate_weights` 72.

### campaign layer and evaluation

- **`campaign.py`**: turns `configs/campaign.yaml` into objects and runs. It writes the campaign fingerprint,
  enforces the clean-tree rule, runs the GPU guard, writes manifests and handles resume.
  `CampaignConfig` 151 (`extra="forbid"`), `dev_campaign_id` 221 (any deviation gets its own id),
  `build_trainer` 235, `build_client` 267, `build_searcher` 286 (a new searcher per method x repeat with the
  same sampler seed), `GuardedTrainer` 337 (`ensure_gpu_free` 382: waits until Ollama has unloaded, asks for
  an unload after 5 s, raises `GPUBusy` after 60 s; `TrainerBroken` after 3 crashes in a row, 422-426),
  `guard_trainer` 430, `code_fingerprint` 482, `require_clean_tree` 521, `campaign_fingerprint` 543,
  `check_campaign` 572 (`CampaignMismatch`), `run_one` 823 (digest check before LLM runs 851-855; server
  failures turn the run into `llm_server_failure`, 901-918), `server_failures` 927, `run_reference` 944,
  `block_plan` 1015 (rotated order), `run_campaign` 1025.
- **`eval/freeze.py`**: freezes one selection per run (config plus weights sha256) into
  `results/<cid>/selections.json` before the test set is touched, then prints the git commands for the tag
  `selections-frozen`. The code never commits or tags.
  `SELECTION_RULE` 39, `_selection_for_run` 121 (re-hashes the weights), `missing_runs` 191,
  `collect_selections` 211 (completeness, fingerprint, manifests), `freeze_selections` 267, `tag_exists` 294,
  `dirty_files` 298, `tag_commands` 322, `freeze_for_tag` 332.
- **`eval/test_eval.py`**: the one-shot test evaluation, with guards that refuse before any model is loaded.
  `ultralytics_val` 76 (the same `validate_weights`, split `test`), `check_frozen` 95 (tag present and the
  file equals the tagged version), `fingerprint_test_set` 115, `evaluation_args` 138 (`fixed_train_args.yaml`
  must be the file the campaign ran with), `evaluate_selections` 189 (once only, 225-238; weights hashes
  checked before the first evaluation, 241-250; `--force` keeps the old file, 253-254).
- **`eval/aggregate.py`**: builds tidy tables from a campaign directory. Descriptive statistics and paired
  per-repeat differences only, no p-values.
  `load_trials` 98, `load_runs` 149, `load_campaign` 251, `run_table` 267, `method_summary` 320 (mean, SD
  with ddof 1, min, max), `paired_differences` 340, `paired_summary` 372 (mean, min and max differences, and
  the number of repeats ahead), `best_so_far` 402, `anytime_per_run` 417, `anytime_summary` 448,
  `build_tables` 565, `export_tables` 604.
- **`data/split.py`**: splits by source **recording**, never by frame. In the fallback used here, whole
  recordings are held out as the test split first.
  `DEFAULT_GROUP_REGEX` 49, `group_key` 75, `assign_groups` 89 (an unmatched frame is an error, not a group
  of its own), `group_warnings` 102, `split_groups` 118 (seeded greedy train/val), `hold_out_test_groups` 158
  (greedy start plus local search, frames first, then instances), `split_with_held_out_test` 235,
  `check_test_overlap` 274, `check_groups_disjoint` 287.

Also worth knowing: `core/protocols.py` (`Trainer` 13, `Searcher` 30, `ProposalFailed` 42),
`trainers/mock.py` (`MockTrainer` 60; synthetic scores only), `agent/scripted.py` (`scripted_client` 84; the
stand-in behind `--fake-llm`, not intelligent), `trainers/ultra_env.py` (`isolate_ultralytics` 69),
`analysis/decision_quality.py` and `analysis/trace.py` (`render_trace` 86).

---

## (c) 30 likely examiner questions

Keep answers short, and point to the file and line when it helps. If you do not know something, say so.

**Fairness and budget**

1. **How do you make the comparison fair?** By construction. There is one loop, `core.runner.run_search`
   (runner.py:55). Every method only implements `propose` and `observe`. The loop owns validation (107),
   duplicate rejection (108), the ledger (122, 125), the paired seeds (123), the trainer and the selection
   (`select_best`, 32). `build_searcher` (campaign.py:286) builds a new searcher per method x repeat with the
   same sampler seed. The block order is rotated per repeat (`block_plan`, 1015). The same fixed training
   args and the same `validate_weights` apply to everyone.
2. **How exactly is the budget enforced?** B = 2400 GPU-s per search. A trial may start only if remaining >=
   130 s (`can_start`, budget.py:50), and it is granted the whole remainder (53). Its cost is the wall time
   the **parent** measures from spawning the worker to its exit (ultralytics_trainer.py:324, 350), so
   start-up, training, validation and the re-validation are all charged. Failed trials are charged.
   Rejections and LLM time are not. The GPU-guard wait happens before the clock starts (campaign.py:418-421).
   An overrun sets remaining to 0 and ends the search, so a search can never use more than B + 60 s (plus
   the time to kill the process).
3. **Soft stop vs hard kill?** The soft stop is the normal path. After every epoch the worker stops if
   `elapsed + mean_epoch + reserve > grant` (`should_soft_stop`, _train_worker.py:106; callback 145-165),
   with reserve = 1.5 x the slowest validation-plus-checkpoint time + 10 s. Training ends after that epoch,
   `best.pt` is re-validated, and the trial is TRUNCATED **and scored**. The hard kill is the safety net: the
   parent kills the whole process group at grant + 60 s (ultralytics_trainer.py:319, 344-346). The trial is
   then TIMEOUT: no score, but charged.
4. **Why grant the whole remainder instead of a fixed slice per trial?** Every configuration stays possible
   at any time, and planning the budget becomes part of each method's skill. A fixed slice would favour
   cheap configurations. We do not use Ultralytics `time=`, because it re-plans the epochs and the
   learning-rate schedule (D4). The cost: truncated trials are scored although their schedule did not
   finish.
5. **Why is LLM time not charged?** The research question is about how the GPU budget is allocated.
   `keep_alive: 0` and the GPU guard keep the LLM off the GPU during training, so LLM time does not slow
   the trials. It is not hidden: calls, tokens and latency are logged per search (each call takes 6-13 s).
   Honest caveat: on one machine it adds wall time. A comparison of total elapsed time would penalise the
   agent, and we list this as a threat to validity.
6. **The agent has a cost model and the baselines do not. Is that fair?** It is a deliberate asymmetry, and
   it is reported as a confound (PROTOCOL Section 13). Random search and TPE are the standard, cost-unaware
   baselines. The cost model is the agent's tool, comparable to a human knowing roughly how long a run takes.
   Both LLM variants share the same pilot priors (`results/pilot_costs.json`, hash in the fingerprint), and
   the online refinement uses only the current search's trials (cost_model.py:127-136). A cost-aware
   multi-fidelity method such as Hyperband would be a stronger baseline; it is future work.
7. **Why TPE with `n_startup_trials=3`?** Optuna's default is 10 random startup trials. The pilot predicts
   only about 6 random trials per search (cheapest configuration about 116 s, most expensive about 842 s),
   so with the default, TPE would be random search for the whole budget. With 3, about half of each search
   is model-based. `multivariate=True` models interactions. Duplicate suggestions are answered from the
   history at no cost (tpe.py:66-72). It is fixed in `campaign.yaml` and in the fingerprint. Honest: TPE
   with about 6 observations is weak by nature, and that comes from the budget.

**Agent and LLM**

8. **Why a local LLM and not an API model?** Nothing about the patient data can leave the machine. The
   prompts contain only numbers anyway, but a local model removes the question. The weights are fixed and
   checked by digest (`56671c2ab938`, llm_client.py:173-189). There are no fees and no rate limits. The
   cost: a 9B 4-bit model is weaker than frontier models, and our results say nothing about larger ones (D1).
9. **Why JSON-schema constrained actions instead of native tool calling?** In Ollama 0.40.21 the arguments
   of native tool calls are not schema-constrained, and `tools` combined with `format` returned no tool
   calls at all (a development finding, D2). With `format=<schema>`, decoding is grammar-constrained: only
   the 7 keys, the 4 action names and the grid values can come out, and string lengths are capped
   (actions.py:68-84). Numeric ranges and rules across fields are not enforced by the grammar, so
   `parse_action` re-checks everything (113-171) and allows 2 repairs.
10. **What does the LLM see? Could patient data leak?** It sees numbers, enum values, text written by the
    code, its own plans and lessons, and one task sentence. The task sentence is refused if it looks like a
    path (prompts.py:46-64). Trials are named t00, t01 (tools.py:23). It never sees images, file names,
    paths, `applied_args` or error strings. The client accepts loopback addresses only and ignores proxies
    (llm_client.py:96-101, 120). `tests/test_agent_privacy.py:111` checks every message sent in both
    variants.
11. **What if the LLM produces an invalid action?** The parser returns readable errors, and the agent gets
    a repair message (llm_searcher.py:149-158). After 2 repairs or 6 turns, `ProposalFailed` is raised
    (154, 178). The loop charges no GPU time and counts a rejection (runner.py:87-97). Three failures in a
    row end the search (`proposal_failures`), and so do 25 rejections in total. If the loop rejects a
    proposal (outside the grid or a duplicate), the agent sees the error in its next state message
    (`on_rejected`, 180). All of this is reported as decision quality (RQ3).
12. **What if Ollama crashes or times out?** Transport errors are retried twice with backoff; a 300 s read
    timeout is not retried (llm_client.py:118-130). The failure becomes an `LLMError`, so the decision is a
    proposal failure. After the search, `server_failures` (campaign.py:927) finds such errors in decisions
    and reflections. The run is then marked `llm_server_failure`, its `search_result.json` is renamed, and
    the campaign stops (901-918). The run is redone from scratch with `--restart-run` (moved to
    `_aborted/`) and logged in the deviations log. A run is never redone because of its results. An
    *invalid* reflection reply is the model's own failure: it is counted and the search continues
    (llm_searcher.py:196-203).
13. **What happens on an out-of-memory error or a crash?** The worker classifies the exception
    (`classify_exception`, _train_worker.py:83): FAILED_OOM or FAILED_ERROR. The trial is charged and has no
    score. The LLM sees the status in the history table, and TPE is told FAIL. If Ultralytics halves the
    batch after a first-epoch OOM, the trial is kept, but `effective_batch` is recorded and counted as a
    WARN. The pilot ran batch 16 for all four model x size pairs without OOM. Three crashed trials in a row
    stop the campaign as `TrainerBroken` (campaign.py:422-426), because then the environment is broken, not
    the configuration.
14. **What does reflection add, and how does the ablation isolate it?** After each trial, `llm_reflection`
    makes one extra call (`observe`, llm_searcher.py:184-205). It writes one lesson of at most 280
    characters, and the last 8 lessons appear under LESSONS in every later state message.
    `llm_no_reflection` makes no call at all (185-186). The decision prompts are identical except for
    `REFLECTION_NOTE` and the LESSONS block (prompts.py:105, 269; tested in `tests/test_agent.py:422`). Both
    variants see the same history table, cost table and tools. The self-assessed `hypothesis_supported`
    label is stored but never shown, because it would be a second reflection-only channel. So H2 measures
    the effect of the written lessons. One residual difference remains: reflection calls advance the per-call
    seed counter (99), so the decision seeds differ after the first reflection.
15. **Why a fresh conversation per decision?** It keeps the prompt bounded (`num_ctx` 16384, truncation off,
    an error if fewer than 2000 tokens of headroom remain, llm_client.py:156). It also means experience
    carries over only through the history table (both variants) and the lessons (reflection only), which is
    what makes the ablation clean. The cost: the agent forgets its earlier reasoning unless it wrote it
    into a lesson (D9).

**Data, selection, evaluation**

16. **Why split by recording and not by frame?** The data has 4 frames per 3-second clip, and neighbouring
    frames are nearly identical. A frame-level split would put almost the same image in train and val. That
    inflates exactly the validation score that every method maximises, and it rewards overfitting to
    validation. Whole recordings go to one split (split.py:118, 158). A frame whose recording cannot be
    identified is an error (89). `check_groups_disjoint` (287) guarantees one split per recording, and a
    perceptual-hash check counts near-copies across splits (D7).
17. **How do you prevent test leakage?**
    (1) Whole recordings are held out before the train/val split.
    (2) The training `data.yaml` has no `test` key, the trainer refuses one (ultralytics_trainer.py:240),
    and `split="val"` is pinned (136).
    (3) `TrialRecord` has no test field and forbids extra keys (types.py:136-139).
    (4) `CILIA_TEST_YAML` is set only for the test step.
    (5) The selections are frozen by weights sha256, committed and tagged `selections-frozen`.
    `evaluate_test.py` refuses unless the tag stores the same file (test_eval.py:95), the fixed args are the
    campaign's (138) and every weights hash matches (241-250).
    (6) The test set is evaluated once; a rerun is refused (225-238), and `--force` keeps the old file and
    must be logged.
18. **Why is your test set not the earlier study's external set?** It was planned, but it turned out to be
    unlabelled. We used the fallback written into the protocol before the tag (PROTOCOL Section 3.1): 7
    whole recordings (200 frames, 350 instances) held out from the labelled export. This is a deviation from
    the proposal. Honest: the code has no patient identifiers, so different recordings are not guaranteed
    to come from different patients.
19. **Why split seed 2? Is that cherry-picking?** No. The rule was fixed and recorded before any training
    (PROTOCOL Section 0.2, item 2): take the lowest of seeds 0-4 whose split is closest to 60/20/20 frames
    with at least 4 recordings each in val and test. It looks only at split counts, never at model scores.
    The result is train 596 frames / 11 recordings / 1005 instances, val 200 / 7 / 399, test 200 / 7 / 350.
    The split file's sha256 is in the protocol.
20. **What exactly is the selection score?** The validation mask mAP50-95 of the trial's `best.pt`,
    re-validated once by `validate_weights` (_train_worker.py:243): FP32, `overlap_mask=False`, `rect`, batch
    16, `max_det` 1000. The test uses the same function with the same arguments (test_eval.py:76-85).
    Ultralytics' own final validation is removed (_train_worker.py:199-216): on CUDA with AMP it would run
    in FP16 with twice the batch, and it would be a second paid pass. Caveat: within a trial, Ultralytics
    picks `best.pt` by its fitness (box + mask mAP50-95), not by mask mAP alone.
21. **Why `warmup_bias_lr: 0`?** We need an explicit optimizer (AdamW), because `optimizer=auto` ignores
    `lr0`, which is a searched dimension. With an explicit optimizer, Ultralytics keeps its default bias
    warm-up from 0.1, and one bias step at 0.1 destroyed the pretrained mask head on coco8-seg (0.000
    against 0.3326 with 0.0). Only `auto` resets it to 0, so 0.0 also gives `ref_defaults` and every other
    trial the same warm-up. The trainer refuses the bad combination (`check_warmup_bias_lr`,
    ultralytics_trainer.py:74), and `check_env.py` reports FAIL.
22. **Why `overlap_mask: false` and `max_det: 1000`?** On MPS, the default `overlap_mask: true` made
    in-training validation take about 82 s per epoch, against 2.6 s with `false` and the same accuracy
    (measured on BBBC038v1). One-class masks need no overlap merging. `max_det` 300 caps recall on dense
    images. 1000 is harmless for cilia and cost about 0.2 s per pass. Both may be set only in
    `fixed_train_args.yaml` (`FIXED_ONLY_KEYS`, ultralytics_trainer.py:54).
23. **Your pilot reached only 0.15-0.22, but the earlier study reported 0.36. Why?** The pilot trained for
    3 epochs, only to measure costs, so its models are undertrained. The earlier study trained for 50-100
    epochs on a different split (796/200 frames), and its 0.317 came from its own test set. The numbers are
    not comparable. Our searched trials run 10-30 epochs, and the two 50-epoch references give context
    outside the budget.

**Statistics, validity, provenance**

24. **Why R = 3 and no p-values?** Compute: 12 searches x 40 GPU-min, plus LLM time, plus about 2.1 h of
    references, is about 10.5 h, one night on one Mac. With 3 pairs, an exact two-sided Wilcoxon test cannot
    go below p = 0.25, so a significance claim would be misleading. Rule: a difference is **consistent**
    only if it has the same sign in all 3 repeats, and it is reported with its mean, min and max against
    the between-repeat SD. Anything else is inconclusive, and null results are reported in the same way.
    Even a consistent sign happens by chance with probability 0.25.
25. **What are the main confounds?**
    - Richer observations: the agent sees curves, costs and a description of the trainer, while TPE sees
      only configuration-score pairs.
    - LLM priors: the model may know typical YOLO settings. F1 separates an early lead (priors) from a lead
      that grows (feedback), but cannot rule priors out.
    - Cost awareness, which favours the agent.
    - Uncharged LLM time.
    - Decision seeds that diverge between the two variants.
    - Wall-clock noise and the thermal state of a laptop. The rotated block order spreads slow drift, not
      random noise.
    - MPS is not bit-reproducible.
26. **Limitations?**
    - Three repeats.
    - One dataset with hand-drawn, subjective labels, and one test set.
    - One machine (MPS, fp32).
    - One LLM, one prompt and fixed sampling settings.
    - A small grid (108 cells; about 6 trials per search).
    - The cost model ignores the augmentation profile.
    - Truncated trials are scored.
    - `best.pt` is picked by box + mask fitness.
    - No retraining on train + val.
    - `ref_manual` is an approximate reconstruction (the original `args.yaml` was not found).
    - Lessons and support labels are the LLM's own judgement.
27. **Deviations from the proposal?** From the paper's Table "Deviations":
    - Proposal: multimodal API LLM. Now: local Qwen 9B, numbers only.
    - Proposal: HPC jobs. Now: one M4 Pro, synchronous trials.
    - Proposal: the agent does data checks, selection and reports. Now: scripts do these, which gives the
      same selection rule for everyone and keeps the test isolated.
    - Proposal: YOLOv8n/s/m. Now: n and s, at most 640 px, at most 30 epochs, so that enough trials fit.
    - Budget and repeats were set by the compute schedule, not by the pilot.
    - Near-duplicates are counted, not removed.
    - No final retraining.
    - Grouping by recording, not by patient.
    - The test set is held-out recordings, not the external set (unlabelled).
    - The Windows RTX 5070 PC was dropped before the tag.

    Deviations from protocol-v1 itself go into PROTOCOL Section 14 (`<fill in>` if there are any).
28. **How do you know the code that ran is the code in the repository?** The first run of `main_v1` wrote
    `campaign_fingerprint.json` (campaign.py:543-565). It holds the data content hash, the config and pilot
    hashes, the seeds, the budget, the grid hash, all LLM settings including the task sentence, the TPE
    settings and a sha256 of the package code (482). Every later run must match it (`check_campaign`, 572,
    `CampaignMismatch`). `main_v1` starts only from a clean, committed tree (521). The protocol was tagged
    `protocol-v1` before the first run.
29. **Why this search space and this budget?** 2 x 2 x 3 x 3 x 3 = 108 cells: n/s, 512/640 px, 10/20/30
    epochs, three `lr0` values and three augmentation profiles. The space is small enough that several
    trials fit into a search. The cilia pilot on the Mac measured these seconds per epoch: n@512 11.16,
    n@640 17.06, s@512 19.16, s@640 27.91, plus an overhead of 4.5 s. B = 2400 GPU-s gives about 6 random
    trials per search, and the most expensive configuration (about 842 s) still fits. `min_trial` 130 =
    the cheapest configuration (about 116 s) + the soft-stop reserve. Everything was calibrated from costs,
    never from scores, and fixed before the tag.
30. **What did each of you do?** Tarık: `<fill in>`. Doğukan: `<fill in>`. Fill this in from
    `CONTRIBUTIONS.md`. Both of us can explain every part.

---

## (d) Checklist for rerunning the code in the viva

Do this only **after** the campaign, the references and the test evaluation have finished. While a campaign
runs, do not run pytest, demos, training or anything that uses Ollama or the GPU. Do not export
`CILIA_DATA_YAML` or `CILIA_TEST_YAML` in the viva shell.

The commands below were checked against each script's argparse code; every script also supports `--help`.

```bash
cd ~/Desktop/agen/cilia-agent

# 0. Ollama is running and idle (menu-bar app). Expected: version 0.40.21, model ID 56671c2ab938, no model loaded.
ollama --version && ollama list && ollama ps

# 1. Environment check (flags: --skip-ollama, --device). Expected: no FAIL lines. A WARN for an unset
#    CILIA_DATA_YAML and for the git state is fine in the viva. It prints counts and hashes, never paths.
.venv/bin/python scripts/check_env.py
.venv/bin/python scripts/check_env.py --skip-ollama          # if Ollama is not running

# 2. Fast test suite: no GPU, no LLM, about 20 s (178 tests at the tag)
.venv/bin/pytest -m "not slow and not ollama"
#    optional: .venv/bin/pytest -m ollama   (6 live-LLM tests, a few minutes)
#    optional: .venv/bin/pytest -m slow     (real 1- and 3-epoch trainings on coco8-seg, about 12 s once cached)

# 3. Viva demo without Ollama: scripted stand-in (NOT intelligent) + MockTrainer, 900 synthetic GPU-s, seconds
.venv/bin/python scripts/viva_demo.py --fake-llm

# 4. Viva demo with the real local LLM on the MockTrainer: about 1 min, 3-4 trials, scores marked [SYNTHETIC]
.venv/bin/python scripts/viva_demo.py
.venv/bin/python scripts/viva_demo.py --no-reflection        # the ablation

# 5. Optional: tiny real training on the PUBLIC BBBC038v1 data (no patient images). Tiny space: yolov8n-seg,
#    320 px, 3 or 5 epochs; default --budget 150, --min-trial 20.
.venv/bin/python scripts/viva_demo.py --real-train --data ~/datasets/bbbc038/yolo_v1/data.yaml --device mps
#    if fewer than 2 trials fit: add --budget 300.  Fallback: --data coco8-seg.yaml (4 public COCO images)

# 6. Optional: dry run of the whole campaign pipeline in seconds (writes campaigns/main_v1_mock_<hash>/, never reported)
.venv/bin/python scripts/run_campaign.py --trainer mock --fake-llm
```

Notes for the demo:

- `viva_demo.py` flags (scripts/viva_demo.py:131-139): `--fake-llm`, `--no-reflection`, `--budget`,
  `--min-trial`, `--real-train`, `--data` (default `coco8-seg.yaml`), `--device`, `--campaigns-dir`. It uses
  the campaign code path (`campaign.run_one` -> `core.runner.run_search`) and writes
  `campaigns/viva_<UTC stamp>/<method>/r0/` with `trials.jsonl`, `llm_transcript.jsonl` and
  `manifest.json` (git-ignored). These are safe to open: the transcript contains only what the LLM saw or
  wrote.
- Say it out loud: mock scores are synthetic, and the scripted stand-in is not a model.
- With BBBC038, the agent's task sentence still says cilia. `viva_demo.py` has no option for it and always
  uses `llm.task_description` from `campaign.yaml`.
- Time the BBBC038 run once the day before. Its first run builds the `.npy` disk cache next to the BBBC038
  images, outside the repository.
- Without `--fake-llm`, the demo stops with a readable `LLMError` if Ollama is not running. Start the app
  first.
- Never show these on screen: the cilia data folder, any `campaigns/main_v1/**/worker.log` (it contains
  absolute paths), the console of `evaluate_test.py`, or the earlier study's report (it contains images).

---

## (e) Who covers what (suggestion)

**This is a suggestion only.** Replace it with the real division of work from `CONTRIBUTIONS.md`. Both
students must be able to answer every question above.

| | Tarık Ziya Aykut | Doğukan Gökduman |
|---|---|---|
| Areas | Earlier study and task background; data (export, conversion, split by recording, dedup, BBBC038); trainer (`trainers/`: worker, soft stop and hard kill, `validate_weights`, the `warmup_bias_lr` / `overlap_mask` / `max_det` findings); evaluation (references, freeze, single test evaluation, val-to-test drop) | Agent (`agent/`: prompts, actions, tools, cost model, memory, reflection); LLM (local Ollama, JSON-schema decoding, privacy of prompts); campaign (`core/` loop and ledger, `campaign.py`: fingerprint, clean tree, GPU guard, resume); analysis (tables, figures F1-F5, decision quality, R = 3 statistics) |
| Code tour files | `data/split.py`, `trainers/*`, `eval/freeze.py`, `eval/test_eval.py` | `core/*`, `agent/*`, `searchers/*`, `campaign.py`, `eval/aggregate.py` |
| Questions to lead | 3, 13, 16-23, 26, 29 | 1, 2, 4-12, 14, 15, 24, 25, 28 |
| Shared | pitch, 27 (deviations), 30 (contributions), live demo (one types, the other explains) | |
