# Viva preparation

Internal notes for the oral exam of the DSAI 582 project (Tarık Ziya Aykut, Doğukan Gökduman). The protocol
is in [PROTOCOL.md](PROTOCOL.md), the design decisions D1-D19 are in [decisions.md](decisions.md), and the
setup and run times are in [../ENVIRONMENT.md](../ENVIRONMENT.md). Every number here comes from those files,
`configs/` and `results/`, except the two times in Q11, which come from one run's `events.jsonl`, and the
tool-use, duplicate and prediction counts in Q31 and Q43, which we counted post hoc from the six LLM
searches' `llm_transcript.jsonl` and `trials.jsonl`. The earlier study's numbers in Q23, Q26, Q47 and Q48
are historical records, from its report (0.36) or reported by Tarık and logged in PROTOCOL Section 14
(2026-12-19); they are not results of this study. The results are those of tag `results-v1`:
`results/main_v1/` (primary analysis, the registered test set of 200 frames from 7 recordings) and
`results/sensitivity_clean_test/main_v1/` (the sensitivity analysis of PROTOCOL Section 14, 120 frames from
5 recordings). Scores are test mask mAP50-95 of the selected model unless stated otherwise.

Line numbers refer to tag `protocol-v1` (commit `d3372ed`). The code did not change up to tag `results-v1`
(`git diff --stat protocol-v1 results-v1 -- src configs scripts tests` is empty), so the line numbers stay
valid. Paths in the code tour are relative to `src/cilia_agent/`. The literature answers in (f) name the
key of each work in `paper/refs.bib`; a work marked "(not yet cited)" is not in `refs.bib`.

---

## (a) 60-second pitch

About 155 words, about 70 seconds at 130 words per minute.

> Cilia are hair-like structures on airway cells, and segmenting them in microscopy video by hand is slow.
> An earlier study tuned YOLO models for this task by hand. We ask whether an LLM agent that plans every
> training run with an explicit hypothesis selects better models than random search and TPE under the same
> GPU budget, and whether written reflections help. All four methods run through one shared loop, with the
> same trainer, paired seeds, 2400 GPU-seconds per search and one selection rule. The agent is a local
> 9-billion-parameter Qwen model that sees only numbers and text it wrote itself, never images. We tagged
> the protocol in git before the first run, ran three repeats on one Mac, froze the selected models by hash
> and evaluated the held-out test recordings once. On test, TPE selected the best models, and neither agent
> variant was consistently better than random search. With three repeats we report effect sizes, not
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

## (c) 32 likely examiner questions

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
   with about 6 observations is weak by nature, and that comes from the budget. It still selected the
   best models on test (Q43).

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
11. **What if the LLM produces an invalid action?** `parse_action` (actions.py:113-171) returns readable
    errors for a reply that is not JSON, an unknown action, a configuration outside the grid, a configuration
    that is already in the history (146-150) or a missing plan field. The agent gets a repair message in the
    same decision (llm_searcher.py:149-158). A decision ends as `ProposalFailed` for one of three reasons:
    `max_repairs`, when the third unusable reply comes after 2 repairs (153-154); `max_turns`, when 6 turns
    pass without `run_trial` or `stop` (178), for example because of a tool call on the last turn, which the
    grammar still allows (actions.py:72) although the prompt asks for `run_trial` or `stop`
    (prompts.py:243-246); or `llm_error` (144). The loop charges no GPU time, counts the failure as a
    rejection and logs a `proposal_failed` event with its reason (runner.py:87-97; budget.py:78-80). So for
    the LLM methods, the "rejections" in the tables include proposal failures. Three failures in a row end
    the search (`proposal_failures`, runner.py:93-96), and so do 25 rejections in total (80-82). The loop's
    own grid and duplicate check (runner.py:107-119) is the shared defensive layer. For the LLM it does not
    fire in practice, because `parse_action` has already checked the same history; if it did, `on_rejected`
    (llm_searcher.py:180) would show the errors in the next state message (prompts.py:271-275). No code
    rejects a proposal because it does not fit the budget: a trial is granted the whole remainder and
    soft-stopped (budget.py:53-56), and `fits_remaining_budget` from `check_config` is only advice
    (tools.py:68). All of this is reported as decision quality (RQ3).

    *The one rejection in `llm_no_reflection` r1* (from that run's `events.jsonl`): a `proposal_failed`
    event with reason `max_repairs`, at about 678 s left. The agent proposed configurations it had already
    trained, which its HISTORY table already listed, and used up its 2 repair turns. The search then
    continued. It ended with stop_reason `budget_exhausted` at 104 s left, because 104 < `min_trial_seconds`
    130 (campaign.yaml:14): `can_start` is false (budget.py:50-51), so the loop ends without asking for
    another proposal (runner.py:75, 79). Do **not** say that a proposal was rejected because it did not fit
    the remaining budget; the code has no such rule. Read correctly, the event shows that the small model
    sometimes loses track of what it has already tried, even with the history in its prompt.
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
18. **Why is your test set not the earlier study's external set?** It was planned. When the protocol was
    fixed, the copy of that set we had was unlabelled, so we used the fallback written into the protocol
    before the tag (PROTOCOL Section 3.1): 7 whole recordings (200 frames, 350 instances) held out from the
    labelled export. Do not say that the set itself has no labels: records received after the test
    evaluation show that the earlier study annotated it separately, and the pairing of those labels with
    the images is unverified (Q47). This is a deviation from the proposal. Honest: the code has no patient
    identifiers, so different recordings are not guaranteed to come from different patients; grouping by
    recording does not establish patient independence.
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
    3 epochs, only to measure costs, so its models are undertrained. The earlier study's numbers come from
    other data and other settings, so they are not comparable:
    - The 0.36 is the earlier study's validation score. Its training/validation split was 796/200 frames,
      and whether it kept the frames of one video together is unverified. The report's Table 1 lists 0.36 under
      "mAP (Mask)" (Exp. 3, Supervisely validation); Tarık should confirm it is mask mAP50-95.
    - The 0.317 is a **box** mAP50-95 on the earlier study's separately annotated external set of 245
      frames; the mask mAP50-95 on that set was 0.232 (Q48).
    - A checkpoint from the earlier study (`best_99.pt`) was configured for 100 epochs with early stopping
      (patience 20) and lr0 0.01 (PROTOCOL Section 14). Our searched trials run 10-30 epochs, and the two
      50-epoch references give context outside the budget.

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
    - `ref_manual` is an approximate reconstruction. Against the training arguments stored in a checkpoint
      from the earlier study, read after the runs (PROTOCOL Section 14), it has the same model, 640 px, AdamW,
      batch 16 and mosaic and mixup off, but 50 epochs without early stopping (checkpoint: 100, patience
      20), lr0 0.001 (0.01), lrf 0.01 (0.001), `warmup_bias_lr` 0.0 (0.1), no hue or saturation jitter
      (on), milder hsv_v, translate and scale (0.2, 0.05, 0.2 against 0.4, 0.1, 0.5), `overlap_mask`
      false (true) and Ultralytics 8.4.239 (8.3.15).
    - Lessons and support labels are the LLM's own judgement.
    - 20 of the 200 test frames are near-copies of training or validation frames, all in 2 of the 7 test
      recordings
      (Q46).
27. **Deviations from the proposal?** From the paper's Section VI-C, "Deviations from the Proposal":
    - Proposal: multimodal API LLM. Now: local Qwen 9B, numbers only.
    - Proposal: HPC jobs. Now: one M4 Pro, synchronous trials.
    - Proposal: the agent does data checks, selection and reports. Now: scripts do these, which gives the
      same selection rule for everyone and keeps the test isolated.
    - Proposal: YOLOv8n/s/m. Now: n and s, at most 640 px, at most 30 epochs, so that enough trials fit.
    - Budget and repeats were set by the compute schedule, not by the pilot.
    - Near-duplicates are counted, not removed.
    - No final retraining.
    - Grouping by recording, not by patient.
    - The test set is held-out recordings, not the earlier study's external set (the copy we had when the
      protocol was fixed was unlabelled; Q47).
    - The Windows RTX 5070 PC was dropped before the tag.

    Deviations from protocol-v1 itself are in PROTOCOL Section 14: seven entries, six dated 2026-12-18 and
    one clarification dated 2026-12-19, and none of them changed any of the 18 runs.
    - The status line still read "DRAFT" when `protocol-v1` was tagged (an oversight; the tag is binding).
    - Section 7 item 11 describes a fingerprint with the git sha; since commit `bbbb541`, before the tag,
      the fingerprint pins `code_sha256` and the config, pilot and data hashes instead.
    - Documentation and paper edits (commits `363cca2` and `b46250d`) were made during the campaign; the code
      hash did not change.
    - The near-duplicate check ran after the last reference and before the freeze.
    - Declared before any test evaluation: near-copies in 2 of the 7 test recordings, and a sensitivity
      analysis on the 120 frames of the other 5 (Q46).
    - Declared before the test evaluation: how to read the 50-epoch references, which lie outside the
      searchable grid.
    - Recorded after the test evaluation (2026-12-19), a clarification only: the external set was
      unlabelled in our copy, not in the earlier study; its box and mask numbers; and the earlier
      checkpoint's settings against `ref_manual` (Q26, Q47, Q48).

    No run was restarted or aborted, and the test evaluation was neither forced nor resumed (every row of
    `test_results.jsonl` has `forced: false` and `resumed: false`).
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

**Agency and LLM settings**

31. **Is this really an agent, or a script that asks an LLM for hyperparameters?** It is a small agent in
    the ReAct sense, with clear limits. Say both parts.
    - *A loop of actions.* One `propose` call (llm_searcher.py:120-178) is a fresh conversation of up to 6
      turns (139-178). In each turn the model writes a short `reasoning` and chooses one of 4 actions
      (actions.py:30, 68-84).
    - *Tools.* `check_config` (tools.py:43-69) and `get_trial_curve` (99-119) are answered with a
      `TOOL_RESULT` message, and the turn loop continues (llm_searcher.py:170-176).
    - *An action with a real effect.* `run_trial` returns a `Proposal` with the plan (164-169).
      `run_search` then grants the whole remaining budget, starts a real training subprocess and charges its
      wall time (runner.py:122-125; ultralytics_trainer.py:335, 350). `stop` ends the search
      (llm_searcher.py:160-163; runner.py:98-104).
    - *Errors as feedback.* `parse_action` (actions.py:113-171) turns an invalid or duplicate configuration
      or a missing plan field into readable errors, which come back as repair turns
      (llm_searcher.py:149-158).
    - *Feedback across decisions.* Each finished trial is a row of the HISTORY table in the next state
      message (prompts.py:263-268). In `llm_reflection`, `observe` also writes a lesson
      (llm_searcher.py:184-205; `memory.add`, 204) that later state messages show under LESSONS.
    - *What a script does not do.* The next configuration depends on the outcomes so far and comes with a
      checkable hypothesis and a predicted score, and the agent decides when to look something up and when
      to stop.

    Honest limits:
    - `check_config` is a lookup aid. It applies the same grid and duplicate rule as `parse_action` and
      returns the same cost estimate as the COST ESTIMATES table that is already in the state message
      (tools.py:54-68, 81-96; cost_model.py:138-141); the grid is in the system prompt. Only
      `get_trial_curve` returns information that the system prompt and the state message do not already
      hold.
    - One trial per decision, and no control during a running trial. `trainer.run_trial` is a blocking call
      (runner.py:124), and the soft stop and the hard kill belong to the trainer, not to the agent. The
      agent cannot stop, extend or inspect a trial while it runs.
    - No chat memory across decisions, only the history table and, in `llm_reflection`, the lessons
      (llm_searcher.py:9).
    - A small action space: one cell of the 108-cell grid per trial. The agent writes no code and sees no
      images.
    - Tool use in the campaign (counted from the six `llm_transcript.jsonl` files; a decision is one
      `propose` call, including the stop decisions and the one failed decision): `check_config` in 19 of
      39 decisions (`llm_reflection` 9 of 16, `llm_no_reflection` 10 of 23), 20 calls in total (9 and 11);
      `get_trial_curve` 0 times; and `stop` 2 times, once per variant, both in repeat 2, with 149 s and 257
      s left. That was more than `min_trial_seconds` 130, so another trial could still have started. The
      paper's 56% and 42% ("Decisions with check_config") are per-run means of the share of decision
      slots (trial indices) with a check, so the failed decision shares a slot with the next one. The
      prompt says "Always check your candidate before run_trial" (prompts.py:121), and about half of the
      decisions had no check. It never read a learning curve, the one tool that returns information
      the state message does not already hold. Say this plainly: it is part of the result (Q43).
32. **Why is thinking off?** Qwen3.5 thinks by default (model card, `qwen35`), so `think: false`
    (campaign.yaml:28) is sent with every request (llm_client.py:145). It was a design decision made before
    the tag, not a measured result: the campaign has no thinking-on arm (campaign.yaml:11, 28). The
    rationale has three parts:
    1. *Context and time per decision.* Each decision must fit the 16k context (`num_ctx` 16384,
       campaign.yaml:30), and one call already takes 6-13 s on the M4 Pro (ENVIRONMENT.md). A hidden
       thinking trace makes every call longer (we did not measure by how much), and that cost repeats in
       every decision of a search, each with up to 6 turns. The client also
       refuses a generation that does not end normally (llm_client.py:154-155), so a trace that ran into
       the limit would become a failed decision.
    2. *Visible reasoning instead.* The action schema puts a short `reasoning` field first
       (actions.py:69-71; at most 400 characters, 32), and the prompt asks for one or two short sentences
       (prompts.py:114-116). The decoder writes the keys in schema order, so the model writes a brief,
       visible rationale before it chooses the action and the configuration. That rationale is part of the
       stored reply in `llm_transcript.jsonl` (llm_searcher.py:114-116) and therefore of the auditable
       decision record. Hidden thinking would not be: the client keeps only `message.content`
       (llm_client.py:170).
    3. *Sampling settings.* Temperature 0.7, top-p 0.8, top-k 20, min-p 0 and presence penalty 1.5
       (campaign.yaml:31-36; the same defaults in llm_client.py:34-40) are the settings the model card
       recommends for non-thinking mode, general tasks (`qwen35`). The card also lists repetition penalty
       1.0; we do not set it, so the Ollama default applies.

    Honest: we do not know whether thinking would have given better decisions. It is one of the fixed LLM
    settings (Q26) and a possible follow-up.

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

# 2. Fast test suite: no GPU, no LLM, about 20 s (182 tests at the tag, 260 on 2026-12-20)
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

**This is a suggestion only.** Replace it with the real division of work from `CONTRIBUTIONS.md`. The viva
is individual: each student is questioned alone on the proposal and the code, and each must rerun the code
alone. So both students must be able to answer every question above and in (f), (g) and (h), and both must
be able to do the rerun below without help.

| | Tarık Ziya Aykut | Doğukan Gökduman |
|---|---|---|
| Areas | Earlier study and task background; data (export, conversion, split by recording, dedup, BBBC038); trainer (`trainers/`: worker, soft stop and hard kill, `validate_weights`, the `warmup_bias_lr` / `overlap_mask` / `max_det` findings); evaluation (references, freeze, single test evaluation, val-to-test drop); the agent loop (decision turns, action parser, tools, shared search loop; tour below) | Agent (`agent/`: prompts, actions, tools, cost model, memory, reflection); LLM (local Ollama, JSON-schema decoding, privacy of prompts, thinking off); campaign (`core/` loop and ledger, `campaign.py`: fingerprint, clean tree, GPU guard, resume); analysis (tables, figures F1-F5, decision quality, R = 3 statistics) |
| Code tour files | `data/split.py`, `trainers/*`, `eval/freeze.py`, `eval/test_eval.py`, and the agent-loop tour below | `core/*`, `agent/*`, `searchers/*`, `campaign.py`, `eval/aggregate.py` |
| Questions to lead | 3, 9-11, 13, 14, 16-23, 26, 29, 31, 47, 48 | 1, 2, 4-8, 12, 15, 24, 25, 28, 32 |
| Shared | pitch, 27 (deviations), 30 (contributions), sections (f) and (g) | |

### Rerun alone, timed (each student)

Each student does checklist (d) steps 0-4 **alone**, in a fresh terminal, with a stopwatch. Target: under 3
minutes in total. Talk while the commands run: say what each step shows, and that mock scores are synthetic
and the scripted stand-in is not a model. Nobody else types.

| Step | Command (from (d)) | Expected | Time (Tarık / Doğukan) |
|---|---|---|---|
| 0 | `ollama --version && ollama list && ollama ps` | seconds; 0.40.21, `56671c2ab938`, no model loaded | `<fill in>` / `<fill in>` |
| 1 | `.venv/bin/python scripts/check_env.py` | no FAIL lines | `<fill in>` / `<fill in>` |
| 2 | `.venv/bin/pytest -m "not slow and not ollama"` | about 20 s, 260 tests (182 at the tag) | `<fill in>` / `<fill in>` |
| 3 | `.venv/bin/python scripts/viva_demo.py --fake-llm` | seconds (ENVIRONMENT.md) | `<fill in>` / `<fill in>` |
| 4 | `.venv/bin/python scripts/viva_demo.py` | about 1 min, 3-4 trials, `[SYNTHETIC]` scores (ENVIRONMENT.md) | `<fill in>` / `<fill in>` |

- `--no-reflection` and steps 5-6 come only if the examiner asks; they are not part of the 3 minutes.
- If Ollama does not answer, do not debug it live: run `check_env.py --skip-ollama` and
  `viva_demo.py --fake-llm`, and say why.
- Rehearse on the Mac only after the test evaluation (see (d)). Before that, Tarık can rehearse on his own
  machine if he has repository access: clone into his own folder, never into the campaign checkout, set up
  the environment as in ENVIRONMENT.md, then run the GPU-free path `check_env.py --skip-ollama --device cpu`,
  `pytest -m "not slow and not ollama"` and `viva_demo.py --fake-llm`.
- One cross-rehearsal per student: one reruns and answers, the other asks questions from (c) and (f) and
  keeps the time. Then swap.

### Agent-loop tour (Tarık leads Q9-11, Q14, Q31)

About 2 minutes, in this order. Paths are relative to `src/cilia_agent/`; line numbers as in (b).

1. `core/runner.py`, `run_search` 55, loop 79-160: `can_start` 79, rejection limit 80-82, `propose` 86,
   `ProposalFailed` 87-97, stop 98-104, grid and duplicate check 107-119, `grant` 122, `trainer.run_trial`
   124 (a real training subprocess; the agent waits), `charge` 125, `observe` 144, history 156.
2. `agent/llm_searcher.py`, `propose` 120-178: state message 126-133, turn loop 139-176, `_chat` 142
   (per-call seed 99, transcript 101-116), `parse_action` 147, repair branch 149-158 (`max_repairs`
   153-154), `stop` 160-163, `run_trial` 164-169, tool branch 170-176, `max_turns` 178. Then `observe`
   184-205: ablation return 185-186, reflection call 193, failed reflection 196-203, `memory.add` 204.
3. `agent/actions.py`: `action_schema` 68-84 (reasoning first, 69-71), `parse_action` 113-171 (`run_trial`
   checks 143-171: grid 144, duplicate 146-150, plan texts 152-157, `expected_val_map` 158-163).
4. `agent/tools.py`: `check_config` 43-69 (grid 54, duplicate 55-57, estimate 58, reserve 59, `fits` 68),
   `get_trial_curve` 99-119, `llm_trial_id` 23.
5. `agent/memory.py`: `LessonMemory.add` 20-27, `render` 36-39. `agent/prompts.py`: `state_message` 249-277
   (LESSONS 269-270, runner errors 271-275), `repair_message` 284-289.

---

## (f) Proposal, literature and concepts

Short answers to the proposal and literature questions. Each names the `refs.bib` keys it relies on.
Q43 uses the results of tag `results-v1`; two further results questions are in (g).

33. **What is the gap compared with AgentHPO, LLAMBO and Zhang et al.?** (`liu2025agenthpo`,
    `liu2024llambo`, `zhang2023llmhpo`, `rodrigues2026llmhpo`, `guo2026asap`) Zhang et al. prompt hosted GPT
    models with dataset and model descriptions on HPOBench tasks with ten evaluations. LLAMBO puts GPT-3.5
    inside Bayesian optimisation on Bayesmark tasks. AgentHPO uses a Creator agent and an Executor agent and
    compares with 100 random-search trials. They use hosted models and budgets counted in trials, and most
    objectives are cheap. Our points: (1) an equal budget in GPU-seconds, failed trials included, with
    trials of 116-842 s, so only about 6 random trials fit; (2) a reflection ablation that removes only the
    reflection call and its lessons; (3) a small biomedical instance-segmentation task, split by recording, with
    validation-only selection and one frozen test evaluation; (4) LLM time is reported (`guo2026asap`). We
    call it a case study, not a benchmark (paper, "Research Gap"). Be ready for Ferreira et al. 2026
    (arXiv:2603.24647, not yet cited): by our literature check, it already compares self-hosted Qwen3.5
    models with Random, TPE, CMA-ES and SMAC under an equal GPU budget, so "a local model against classical
    HPO under an equal budget" alone is not new. Read the paper before you quote it.
34. **How do your lessons differ from Reflexion and ExpeL?** (`shinn2023reflexion`, `zhao2024expel`,
    `chen2026fgssbo`) Reflexion stores verbal feedback on failed attempts and tries the same task again;
    ExpeL extracts insights across training tasks. Both rely on cheap repeated attempts with a clear success
    signal. Our agent writes one lesson of at most 280 characters after each trial and keeps the last 8
    (memory.py:20-27; campaign.yaml:39-40), within one search only (llm_searcher.py:78-79). Each lesson rests
    on a noisy score of a run that costs GPU-minutes, and a search has only a few such runs. There is no
    retry of the same trial and no memory across searches. That is why reflection is tested by an ablation
    (Q14) instead of assumed to help; FGSS-BO reports mixed effects of prose reflection. Huang et al., ICLR
    2024 (not yet cited), find that LLMs struggle to self-correct their reasoning without external
    feedback. Our lessons do get feedback, but only one noisy validation score per trial, so applying their
    finding to us is our inference, not theirs; say it that way. It is a further reason for caution.
35. **Map your agent onto ReAct and the rubric's (a) reasoning and planning, (b) tool calling, (c)
    execution and feedback loop.** (`yao2023react`, `ollamaformat`) ReAct interleaves a thought, an action
    and an observation. Our thought is the `reasoning` field, written first (actions.py:69-71).
    (a) Each `run_trial` carries a hypothesis that, as the prompt asks, names the earlier trial it compares
    with (not enforced by the parser), an expected
    effect and a predicted score `expected_val_map` (actions.py:152-170; prompts.py:125-129), made with the
    budget and the cost table in view (prompts.py:260-262). (b) `check_config` and `get_trial_curve` are
    schema-constrained JSON actions; their results come back as `TOOL_RESULT` messages
    (llm_searcher.py:170-176), and unusable replies get repair turns (149-158). (c) `run_trial` goes into
    the shared loop, which trains (runner.py:122-125); the trial record comes back as a HISTORY row of the
    next state message (prompts.py:263-268), and in `llm_reflection` also as a lesson
    (llm_searcher.py:184-205). Difference from ReAct: the thought is one short JSON field, and the actions
    are not native tool calls (Q9, D2).
36. **Why an agent at all, and not a fixed script or rule?** (`bergstra2012random`, `bergstra2011tpe`) The
    research question is whether an LLM that plans with hypotheses spends a GPU budget better than standard
    search. The agent is the treatment, and the script-like searchers, Random and TPE, are the controls in
    the same loop. A hand-written rule would only encode our own priors. What makes it an agent, and where
    it is limited, is Q31. Where the proposal gave the agent more work (data checks, selection, reports),
    scripts now do it, because these steps must be identical for every method and the test must stay
    isolated (paper Section VI-C, "Deviations from the Proposal").
37. **Why a single agent and not a multi-agent system?** (`liu2025agenthpo`) AgentHPO splits the work into
    a Creator and an Executor agent. In our design the executor is fixed code, the shared loop and the
    trainer (runner.py:55-186, D3), because the comparison needs the same executor for all four methods. A
    second LLM agent, for example a critic, would add LLM calls of 6-13 s each per decision, more ways to
    fail, and one more channel that the baselines do not have, which would weaken the ablation. The
    reflection call uses the same model and the same system prompt (llm_searcher.py:191): a second role,
    not a second agent.
38. **What does mask mAP50-95 mean?** (`cocoeval`, `lin2014coco`) IoU = overlap area / union area of a
    predicted and a true instance mask. At a threshold t, a prediction is a true positive if it matches an
    unmatched true instance with IoU >= t. AP is the area under the precision-recall curve, with predictions
    ranked by confidence. mAP50-95 is the mean AP over the 10 IoU thresholds 0.50, 0.55, ..., 0.95; with one
    class, mAP equals AP (paper, "Metrics and Environment"). Mask and box mAP are computed the same way,
    except that the IoU is computed on pixel masks instead of boxes. For thin, elongated cilia this matters:
    a box around a thin, slanted structure is mostly background, so two boxes can overlap well while the
    masks barely do. The selection score is the validation mask mAP50-95 (runner.py:32-46; Q20); box
    mAP50-95 is a diagnostic only (PROTOCOL Section 11).
39. **How does TPE work, and why `n_startup_trials=3`?** (`bergstra2011tpe`, `akiba2019optuna`) TPE splits
    the observed trials into a small group of the best and the rest, fits one density l(x) to the good
    configurations and one density g(x) to the rest, draws candidates from l(x) and takes the one with the
    highest l(x)/g(x), which corresponds to the highest expected improvement under its model. On our
    categorical grid the densities are smoothed frequencies of the values; `multivariate=True` models the
    dimensions jointly (tpe.py:50). Until `n_startup_trials` trials are finished, Optuna samples at random.
    The default is 10, more than the about 6 trials of a search, so TPE would be random search throughout;
    with 3, about half of a search is model-based (Q7). Honest: with 3-6 observations the "good" group is
    tiny, so TPE is weak in this budget by construction. It still selected the best models on test (Q43).
40. **Temperature 0.7: is the agent reproducible?** (`qwen35`, `ollama`) Sampling is random but seeded:
    call n of a search gets seed `1000*(r+1) + n` (sampler seed, campaign.py:290, 302; per-call counter,
    llm_searcher.py:99). The weights are fixed by digest (campaign.yaml:27; llm_client.py:173-189), the
    server version is pinned (0.40.21), and the prompt text is built deterministically. The settings are
    the model card's for non-thinking mode (Q32), fixed before the tag and part of the fingerprint (Q28). We
    do not claim bit-identical replies across machines or server versions, and MPS training is not
    bit-reproducible: a different score changes the next prompt, and the conversation diverges from there.
    The three repeats therefore sample the agent's behaviour as well as the training noise.
41. **Why were the prediction overlays, auto-labelling and multimodal input from the proposal dropped?**
    (`qwen35`) Privacy: the frames are patient-derived, so only numeric, non-image data reaches the LLM:
    numbers, enum values, code-written text and the model's own text (Q10; tools.py:3-8;
    tests/test_agent_privacy.py:111). An overlay tool, auto-labelling or image input would send images or
    masks to the model, even though the model card lists a vision encoder. Side effects, not the reason: it
    also keeps the information gap to TPE and Random smaller, and it keeps the transcripts safe to open and
    quote. Cost: our results say nothing about what inspecting predictions would add (paper, "Deviations
    from the Proposal"). On pseudo-labels, Vaezi and Quinn (`vaezi2024cilia`) report a validation Dice of
    0.569 on pseudo-labelled videos against a test Dice of 0.233 on manually annotated ones. Confirm the
    exact wording of the data permission with Tarık before you quote it.
42. **Why YOLOv8-seg and not U-Net, Cellpose or nnU-Net?** (`jocher2023yolov8`, `aykut2025cilia`,
    `isensee2021nnunet`; U-Net and Cellpose not yet cited) (1) Continuity: the earlier study used YOLO for
    this task, and our question is how to tune a model under a budget, not which architecture is best.
    (2) Instance masks: YOLOv8-seg predicts instance masks, which match the polygon labels; U-Net gives a
    semantic mask that needs post-processing to separate instances. Cellpose is pretrained for cell and
    nucleus shapes, whereas cilia are thin, hair-like structures. (3) Cost and search: a trial takes about
    2-14 GPU-minutes, so several fit into one search, and nnU-Net replaces search with fixed rules from a
    dataset fingerprint, which would leave nothing to search. Other architectures are future work.
43. **"If your agent lost to random search / TPE, what is the contribution?"** (`bergstra2012random`,
    `rodrigues2026llmhpo`, `chen2026fgssbo`) Use the words of the decision rule: "consistent" only if the
    sign is the same in all 3 repeats, otherwise "inconclusive" (Q24). Say the result first, plainly: TPE
    selected the best models on test; neither agent variant was consistently better than random search,
    and both were at the level of the references.

    *Result* (primary test set, 200 frames from 7 recordings; r0 / r1 / r2, then mean ± SD;
    `test_results.jsonl`, `summary_paper.csv`):
    - TPE .209 / .212 / .233, .218 ± .013.
    - LLM+R .177 / .209 / .194, .193 ± .016.
    - LLM-R .193 / .182 / .201, .192 ± .010.
    - Random .204 / .184 / .187, .192 ± .011.
    - Context only, 50 epochs outside the grid and the budget (about 1331-1414 GPU-s each, against
      2143-2386 GPU-s per search, `runs.csv`): Ref. defaults .205 / .177 / .213, .199 ± .019; Ref. manual
      .205 / .184 / .188, .192 ± .011.

    *Hypotheses* (PROTOCOL Section 2; per repeat, then mean; `paired_summary.csv`, H2 from `runs.csv`):
    - H1b, LLM+R - TPE: -.032 / -.003 / -.039, mean -.024. Consistent, against the hypothesis.
    - H1d, LLM-R - TPE: -.016 / -.030 / -.031, mean -.026. Consistent, against the hypothesis.
    - H1a, LLM+R - Random: -.027 / +.025 / +.007, mean +.002. Inconclusive.
    - H1c, LLM-R - Random: -.011 / -.003 / +.014, mean +.000. Inconclusive.
    - H2, LLM+R - LLM-R: -.016 / +.027 / -.007, mean +.001. Inconclusive.

    The between-repeat SDs are .010-.016, so the means of H1a, H1c and H2 are well inside the noise. A
    consistent sign still happens by chance with probability 0.25 (Q24): say "TPE was ahead of both agents
    in every repeat", not "TPE is better". TPE - Random (+.004 / +.028 / +.046) is not a registered
    hypothesis; mention it only as a description.

    *The validation lead did not carry over.* On validation, LLM+R had the highest mean selected score
    (.342; TPE .339, Random .328, LLM-R .318), LLM+R - TPE was +.003 (ahead in 2 of 3), and reflection was
    ahead of the ablation in 3 of 3 (+.004 / +.032 / +.037, mean +.024). On test, the first became
    consistently negative and the second inconclusive. Validation differences are not the registered
    endpoint; we name them so that nobody mistakes them for one.

    *Why* (post hoc interpretation of descriptive counts, RQ3 and E1-E4):
    - The drop from validation to test is .11 to .16 in every one of the 18 runs, larger than any
      difference between the methods' validation means (at most .024). A validation lead of .003 says
      nothing about test (Q45).
    - Selection optimism: each search reports the maximum of 4-9 noisy validation scores on the same 200
      frames. LLM+R, the method with the highest validation score, also has the largest mean drop (.149,
      against .121-.136 for all other methods, references included).
    - Sparse tool use: `check_config` in 19 of 39 decisions and `get_trial_curve` never (Q31). The agent
      did not use the learning curves, an information channel that TPE does not have.
    - Over-confident predictions: the predicted validation score was above the achieved one in 14 of 14
      completed LLM+R trials and in 20 of 21 LLM-R trials (counted from `trials.jsonl`). MAE .070 and
      .139, Spearman +.06 and -.40 (`decision_quality_summary.csv`), so the predictions did not rank the
      configurations.
    - Re-proposals: 1 (LLM+R) and 5 (LLM-R) `run_trial` attempts repeated a configuration that had already
      been trained (counted from the transcripts; the paper's agent-diagnostics table gives the same
      numbers). `parse_action` caught all of them; three in one LLM-R decision caused its one proposal
      failure (Q11).
    - Described, not explained: LLM-R selected the same configuration in all 3 repeats (YOLOv8n-seg, 640
      px, 30 epochs, `lr0` 0.003, heavy) and tried YOLOv8s-seg in 1 of its 21 trials. TPE tried it in 11
      of 18, and all three TPE selections are YOLOv8s-seg at 640 px with light augmentation
      (`test_results.jsonl`, `trials.jsonl`). With 3 repeats we cannot say that this is why TPE won.

    *What the project still contributes:*
    1. A pre-registered, budget-matched protocol. Methods, budget, seeds, the selection rule and the
       decision rule were tagged in git (`protocol-v1`) before the first run. Every search used 2143-2386
       of its 2400 GPU-s. The negative result is reported by the same rule as a positive one would have
       been, and the comparison was not tuned afterwards.
    2. A reflection ablation that isolates the lessons. The reflection variant had the higher selected
       validation score in 3 of 3 repeats, was better calibrated (MAE .070 against .139), made fewer
       invalid actions per decision (.06 against .23, `decision_quality_paper.csv`) and tried YOLOv8s-seg
       more often (7 of 15 trials against 1 of 21). Its test score was not higher (H2 inconclusive, mean
       +.001). With three repeats, and sampling seeds that also differ between the variants, describe
       this, do not call it an effect of reflection: the agent searched differently, but did not find
       better models on test.
    3. A frozen, single test evaluation: the selections were frozen by weights sha256 under
       `selections-frozen` and evaluated once, with no forced or resumed row, and the results are tagged
       `results-v1`.
    4. An auditable decision record: every hypothesis, prediction, tool call and lesson is in the
       transcripts. That is why we can say why the agent did not win (the counts above), not only that it
       did not.
    5. The near-copy finding was logged and handled by a sensitivity analysis declared before the test
       evaluation. On the clean subset, TPE still has the highest mean (Q46).
    6. It fits the literature: random search is a strong baseline when only a few hyperparameters matter
       (`bergstra2012random`); a budget-matched study traced an LLM's early lead to a default
       configuration (`rodrigues2026llmhpo`); FGSS-BO reports mixed effects of prose reflection
       (`chen2026fgssbo`). In our 108-cell grid a search ran only 4-9 trials (Random 7-8, TPE 5-7,
       `runs.csv`). Q7 and Q39 call TPE weak in this budget by construction; it still selected the best
       models, so never make that claim without this result.

    One-sentence version: "Under a matched GPU budget, our 9B agent did not beat TPE; with reflection its
    validation scores were higher in every repeat, but its test scores were not; the protocol and the logs
    let us show this and trace why."
44. **What did you expect, and was improvement guaranteed?** (`liu2025agenthpo`, `zhang2023llmhpo`) The
    directional hypotheses were fixed in PROTOCOL Section 2: H1, an LLM variant selects a better model than
    Random or TPE (H1a-H1d); H2, `llm_reflection` selects a better model than `llm_no_reflection`. Reports
    that LLM-based HPO is competitive with few trials motivated them (paper, Introduction), but improvement
    was a hypothesis, not a promise, and a null or negative result is reported in the same way as a
    positive one. RQ3 (decision quality) is descriptive. No H1 or H2 hypothesis was supported on test
    (Q43).

---

## (g) Results: validation-to-test drop and near-copies

Both questions follow from the results of tag `results-v1`. The numbers are mask mAP50-95 of the selected
models, r0 / r1 / r2 where three values are given.

45. **Why is there such a big drop from validation (~0.34) to test (~0.19)?** The method means are .318-.342
    on validation and .192-.218 on test (`summary_paper.csv`). Per run, the drop is .108 to .157 in all 18
    runs. The method means of the drop are .121 (TPE), .126 (LLM-R), .136 (Random) and .149 (LLM+R), and
    .128 and .136 for the two references (`test_results.jsonl`). The protocol asks only to describe the
    drop (E4); the explanation below is post hoc, and we cannot split it exactly into its parts.
    - *A shift between held-out recordings.* Validation and test are two different sets of 7 whole
      recordings (200 frames each, 399 and 350 instances; `data_summary.json`). With so few recordings,
      which recordings land in which split moves the score a lot. The references show this most clearly:
      each is a single trial, so there is no selection among configurations, and they still drop .108 to
      .152.
    - *Selection optimism.* A search reports the maximum of 4-9 validation scores, all measured on the
      same 200 frames, and the maximum of noisy estimates is biased upwards. Within each trial, `best.pt`
      is also the best epoch on validation fitness, for every method and the references (Q20). LLM+R, the
      method with the highest validation score, has the largest drop. But TPE's drop (.121) is smaller
      than the references' (.128, .136), so with 3 repeats this part cannot be measured separately.
    - *Not leakage.* Leakage would make the test easier, not harder. Validation has no frame within Hamming
      distance 4 of a training frame, and test has 20 (Q46). On the 120-frame subset without the two
      affected recordings, every method scores lower, and the drop grows to .143-.180 (method means,
      `results/sensitivity_clean_test/main_v1/`).
    - *What follows.* Differences of at most .024 between the methods' validation means are small next
      to a drop of .11-.16 that varies by about .05 between runs. That is why the held-out test is the
      primary endpoint, evaluated once, and why a validation lead is never reported as a result (Q43).
    - *What would settle it:* several validation and test splits over recordings (cross-validation). It
      did not fit the compute budget; it is future work.
46. **You found near-copies between test and train. What did you do, and does it change the
    conclusion?**
    - *What we found.* The perceptual-hash check (`prepare_data.py dedup`, 64-bit pHash, thresholds 4 and
      8) ran after the last reference and before the freeze (`data_summary.json`, PROTOCOL Section 14).
      No validation frame is within distance 4 of a training frame (20 are within 8). Of the 200 test
      frames, 20 are within 4 of a training or validation frame (28 within 8), 12 of them at distance 0. All 20 come from 2 of the 7 test
      recordings (16 of 36 and 4 of 44 frames). The split is by recording name, and the code has no
      patient identifiers, so nothing rules out the same scene under two recording names (Q18).
    - *What we did.* We logged it in PROTOCOL Section 14 and declared, before any test evaluation, that
      the primary analysis stays the full registered test set. We added a sensitivity analysis: the same
      frozen selections were evaluated once on the 120 frames of the 5 test recordings without such
      near-copies, from a copy of `selections.json` frozen under the same tag
      (`results/sensitivity_clean_test/main_v1/`). No frame was removed and nothing was re-split or
      retrained. The subset was fixed before any test score existed.
    - *Subset results* (r0 / r1 / r2, mean): TPE .164 / .193 / .200, .186; LLM-R .174 / .152 / .199,
      .175; Ref. manual .172 / .169 / .166, .169; LLM+R .152 / .162 / .172, .162; Random .173 / .136 /
      .158, .156; Ref. defaults .159 / .146 / .163, .156.
    - *Paired signs on the subset* (full-set signs in Q43):
      - H1b, LLM+R - TPE: -.012 / -.031 / -.027. Consistent against the agent, as on the full set.
      - H1d, LLM-R - TPE: +.010 / -.041 / -.0004. Inconclusive; consistent on the full set.
      - H1c, LLM-R - Random: +.001 / +.016 / +.041. Consistent in favour of LLM-R; inconclusive on the
        full set.
      - H1a, LLM+R - Random: -.021 / +.026 / +.014. Inconclusive, as on the full set.
      - H2, LLM+R - LLM-R: -.022 / +.010 / -.027. Inconclusive, as on the full set.
    - *Does it change the conclusion?* Not the registered one: the primary analysis is the full test set.
      The subset agrees on the main point: TPE has the highest mean, it is ahead of LLM+R in every repeat,
      and no agent variant is ahead of TPE in every repeat. Two verdicts change. H1c turns on a
      margin of .001 in r0. H1d becomes inconclusive because LLM-R was ahead of TPE by .010 in r0 (r2 is
      almost a tie, -.0004). Report them as sensitivity results, not as new
      findings; they show how fragile a three-repeat sign rule is with 5-7 test recordings. Every method
      scores .017-.043 lower on the subset than on the full set (mean over repeats), which fits
      near-copies making the full test optimistic. The two removed recordings may also differ in other
      ways, so do not claim that the near-copies alone explain it.

---

## (h) The earlier study and its external set

Both answers rest on the earlier study's records as logged in PROTOCOL Section 14 (2026-12-19). They give
context only and never enter the method ranking.

47. **Why didn't you test on the earlier study's 245 external frames?**
    - *When the protocol was fixed* (18 December), the copy of that set we had was unlabelled, and we had no
      labels for it in a verified form paired with the images. So we used the fallback written into the
      protocol before the tag: 7 held-out recordings of the labelled 996-frame export (PROTOCOL Sections
      0.2, item 2, and 3.1; Q18). This is our reason; Tarık still has to confirm it.
    - *What we know now.* The earlier study annotated that set separately: 245 frames, 5 from each of 49
      videos, 492 instances, 5 background frames. A recovered archive holds 245 YOLO label files with
      matching counts, but whether each file belongs to the right original image is not verified. So
      "unlabelled" was true of our copy only. Say it that way.
    - *Why not now.* The registered analysis has one test evaluation of the frozen selections, and it is
      done (Q17). An evaluation on the 245 frames now would be a new, post hoc analysis and would be
      reported as one. It would first need the original images matched to verified labels, permission to use
      them, and a check that none of the 49 videos overlaps the recordings our models were trained and
      selected on. None of this has been done, and nothing was evaluated on these frames.
    - *Not labels.* The January 2026 exports in COCO format contain model predictions, not manual
      annotations. This study never used them: its labels are the manual polygons of the Supervisely
      export (`data_summary.json`: source format `supervisely`, 1754 polygons).
48. **Is the 0.317 of the earlier study comparable to your 0.218?** No.
    - *Different metric.* 0.317 is a box mAP50-95: the earlier study's final log of an existing model on its
      245 external frames gives box precision 0.839, recall 0.744, mAP50 0.742 and mAP50-95 0.317, and
      mask 0.836, 0.742, 0.723 and **0.232** (mask F1 about 0.786). Our 0.218 is TPE's mean test **mask**
      mAP50-95 (Q43); box mAP50-95 is only a diagnostic for us (PROTOCOL Section 11). Q38 explains why a box
      score can be much higher than a mask score on thin cilia.
    - *Different set.* Even the mask score 0.232 is not comparable: it comes from 245 frames of 49 videos
      (their overlap with our recordings was never checked), while our 0.218 comes from 200 frames of 7
      held-out recordings of the 996-frame export (350 instances), with other models, training data and
      settings. So the historical scores stay outside our method ranking.
    - *What we did not do.* We did not score the earlier study's weights on our 200 test frames. Its training
      may have included some of those frames, so it would not be an independent test.
    - *Fitness.* If someone quotes a "fitness" from the earlier logs: in Ultralytics 8.3.15 it is
      0.1 x mAP50 + 0.9 x mAP50-95, summed over box and mask; in our 8.4.239 it is box mAP50-95 + mask
      mAP50-95 (Q20). It is not a mean IoU and not a mask score. The earlier checkpoint also stores
      training-time validation metrics, but which split they were measured on is unverified, so we do not
      quote them.
