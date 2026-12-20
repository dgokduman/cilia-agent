# cilia-agent: an LLM agent for planning and evaluating cilia segmentation training

DSAI 582 course project by Tarık Ziya Aykut and Doğukan Gökduman.

A single LLM agent plans YOLOv8-seg training trials for cilia instance segmentation in microscopy video
frames, under a fixed GPU-time budget of 2400 GPU-seconds per search. The model is local: `qwen3.5:9b-q4_K_M`,
served by Ollama with fixed weights and thinking switched off. Before each trial the agent states a
hypothesis, the effect it expects and a numeric prediction of the validation mask mAP50-95. After the trial,
the `llm_reflection` variant writes a short lesson into a small memory. The agent is compared with three
alternatives: the same agent without reflection (the ablation), random search and Optuna TPE. All four run
through **one shared search loop**, with the same trainer, budget rules, paired seeds and selection rule.
Two fixed reference configurations give context. Each search selects one model on validation data. The
held-out test set is evaluated exactly once, after all selections are frozen by hash and git tag.

Everything (development, pilot, campaign, references, test evaluation and the viva demo) runs on **one
machine**: an Apple M4 Pro with 48 GB unified memory, training on the Apple GPU through PyTorch MPS
(`device: "mps"`). The main dataset is the private cilia frames; the public BBBC038v1 nuclei set is the
backup and the dataset of the viva demo.

## Research question and gap

**RQ1.** Under the same wall-clock GPU budget, does an LLM agent that plans every trial with an explicit
hypothesis select better segmentation models than random search and TPE?

**RQ2.** Do written reflections on past trials improve the agent beyond what its numeric trial history
already provides?

LLM agents and LLM-based methods for hyperparameter optimisation already exist, for example Zhang et al.
(2023), LLAMBO (Liu et al., 2024) and AgentHPO (Liu et al., 2025); see `paper/refs.bib`. They are rarely
evaluated under an explicit GPU-time budget with a reflection ablation on a small medical segmentation task,
and that narrow, controlled setting is what this project contributes. With three repeats per method, results
are descriptive (effect sizes, per-repeat paired differences). We make no claims of statistical significance
or of generality.

## Architecture

```mermaid
flowchart TB
    subgraph LOOP["Shared search loop: core.runner.run_search (identical for every method)"]
        direction TB
        PROPOSE["searcher.propose(history, budget snapshot)"]
        VALID{"in the grid and<br/>not trained yet?"}
        LEDGER[("Budget ledger<br/>2400 GPU-s per search<br/>grant = whole remainder<br/>failed trials charged<br/>LLM time not charged")]
        TRAIN["Trainer: one Ultralytics YOLOv8-seg subprocess per trial (MPS)<br/>GPU guard: waits until Ollama has unloaded the model<br/>soft stop at an epoch end before the grant runs out<br/>hard kill at grant + 60 s<br/>score = validate_weights(best.pt, split val)"]
        OBSERVE["searcher.observe(trial record)"]
        HISTORY[("Trial history<br/>config, status, charged GPU-s,<br/>val mask mAP, plan")]
    end

    subgraph AGENT["LLM agent: llm_reflection / llm_no_reflection"]
        direction TB
        PLANNER["Planner LLM<br/>qwen3.5:9b via Ollama on 127.0.0.1<br/>fresh conversation per decision<br/>one schema-constrained JSON action per turn"]
        GUARD["Guardrails<br/>parse + validate, at most 2 repairs"]
        TOOLS["Read-only tools, no GPU time<br/>check_config: valid? duplicate? cost estimate<br/>get_trial_curve: per-epoch validation curve"]
        REFLECT["Reflection call<br/>llm_reflection only"]
        MEMORY[("Lesson memory<br/>at most 8 lessons<br/>this search only")]
    end

    BASE["Random search / Optuna TPE"]

    PROPOSE -->|"LLM methods"| PLANNER
    PROPOSE -->|"baselines"| BASE
    PLANNER -->|"action"| GUARD
    GUARD -->|"check_config / get_trial_curve"| TOOLS
    TOOLS -->|"TOOL_RESULT"| PLANNER
    GUARD -->|"run_trial: config + hypothesis + expected val mAP"| VALID
    BASE -->|"config"| VALID
    VALID -->|"no: rejected, no GPU time"| PROPOSE
    VALID -->|"yes"| LEDGER
    LEDGER -->|"grant"| TRAIN
    TRAIN -->|"status, charged GPU-s, val mask mAP50-95"| OBSERVE
    OBSERVE --> HISTORY
    OBSERVE --> REFLECT
    REFLECT --> MEMORY
    MEMORY -.->|"LESSONS in the next state message"| PLANNER
    HISTORY -->|"next decision"| PROPOSE

    GUARD -->|"stop"| SELECT
    HISTORY -->|"remaining budget below min_trial"| SELECT
    SELECT["Selection: best validation mask mAP50-95<br/>of the re-validated best.pt"]
    SELECT --> FREEZE["Freeze: sha256 of every selected model<br/>git tag selections-frozen"]
    FREEZE --> TEST["Held-out test set, evaluated exactly once<br/>same validate_weights call, split test"]
```

- The loop, not the searcher, owns validation, the trainer, the ledger, the seeds and the selection rule.
  The methods differ only in how they choose the next configuration.
- The LLM sees only numbers, enum values, text that the code or the model itself wrote, and the one-sentence
  task description from `configs/campaign.yaml` (rejected if it looks like a path or file name). It never
  sees images, file names, paths or error messages; `tests/test_agent_privacy.py` checks this.
- In both LLM variants every decision starts a fresh conversation. Experience therefore carries over only
  through the history table and, in `llm_reflection`, the lessons. The reflection's self-assessed
  `hypothesis_supported` label is stored for the analysis but never shown to the planner, which keeps the
  ablation clean.
- Selection score and test score come from the same function, `trainers.validate.validate_weights`, with the
  same arguments (FP32, `overlap_mask` off, batch and `max_det` from `configs/fixed_train_args.yaml`).

## Repository layout

```
configs/              pre-registered settings: search space (108 cells), fixed training args,
                      augmentation profiles, campaign (dataset id, budget, seeds, LLM), references
src/cilia_agent/
  core/               interface contract: types, search space, budget ledger, THE search loop, storage
  agent/              LLM agent: Ollama client, prompts, JSON actions, tools, cost model, lesson memory,
                      scripted stand-in LLM for tests
  searchers/          random search, Optuna TPE, fixed references
  trainers/           Ultralytics trainer (subprocess worker, soft stop / hard kill), validate_weights
                      (THE validation call), isolated Ultralytics settings, synthetic MockTrainer
  data/               cilia export -> YOLO-seg (video-grouped split, near-duplicate check); BBBC038v1
                      converter; content fingerprint of a dataset (no paths)
  eval/               freeze selections, one-shot test evaluation, tables, figures
  analysis/           decision-quality metrics, decision traces
  campaign.py, cli.py campaign layer: builders, campaign fingerprint, manifests, resume, GPU guard
scripts/              command-line entry points (every one supports --help)
tests/                pytest suite; markers `slow` (real training) and `ollama` (live LLM)
docs/                 PROTOCOL.md (pre-registered protocol), decisions.md (design decisions)
paper/                LaTeX source of the course paper
results/              commit-safe outputs: data summaries, pilot costs, tables, figures (no weights,
                      images or paths)
campaigns/            run outputs, weights and logs (git-ignored)
```

## Quick start (macOS, Apple Silicon)

Full setup details, pinned versions, the overnight checklist and run times are in
[ENVIRONMENT.md](ENVIRONMENT.md).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[train,dev]"   # the PyPI torch wheel includes MPS
ollama pull qwen3.5:9b-q4_K_M                                 # Ollama 0.40.21; `ollama list` ID = 56671c2ab938
.venv/bin/python scripts/check_env.py                         # device "mps" from campaign.yaml; no FAIL lines
.venv/bin/pytest -m "not slow and not ollama"                 # about 20 s, needs no GPU and no LLM
.venv/bin/python scripts/viva_demo.py --fake-llm              # whole pipeline without Ollama
```

The scripts also work without the editable install, because each one adds `src/` to `sys.path`. A Windows
PC with an NVIDIA GPU is no longer part of the project; the short optional CUDA notes are in the appendix of
ENVIRONMENT.md.

## Running the experiment

The commands below assume an activated virtual environment (`source .venv/bin/activate`) and the repository
root as the working directory. The binding rules are in [docs/PROTOCOL.md](docs/PROTOCOL.md).

| Step | Command |
|---|---|
| 1. Prepare the cilia data (counts only, no names printed) | `python scripts/prepare_data.py inventory <export>` <br> `python scripts/prepare_data.py convert --src <export> --out <yolo_dir> --test-src <test_export> --seed 0` (without an external test set: `--test-frac 0.2` instead of `--test-src`, see PROTOCOL.md Section 3.1) <br> `python scripts/prepare_data.py dedup --dataset <yolo_dir>` <br> then `export CILIA_DATA_YAML=<yolo_dir>/data.yaml` (`<yolo_dir>` must be outside the repository) |
| 2. Check the machine | `python scripts/check_env.py` |
| 3. Pilot: measure trial costs | `python scripts/pilot_costs.py`, then calibrate the open items of PROTOCOL.md Section 0 (search space, budget, `min_trial_seconds`, references) |
| 4. Pre-register | commit everything, including `results/pilot_costs.json`, then tag `protocol-v1` (see PROTOCOL.md) |
| 5. Dry run (seconds) | `python scripts/run_campaign.py --trainer mock --fake-llm` |
| 6. Main campaign and references (overnight) | `caffeinate -dimsu sh -c 'python scripts/run_campaign.py && python scripts/run_references.py'` (see the overnight checklist in ENVIRONMENT.md; to resume, run the same command again; for a half-finished run add `--restart-run` to the script that stopped) |
| 7. Freeze the selections | `python scripts/freeze_selections.py --campaign campaigns/main_v1 --tag`, then run the printed git commands yourself |
| 8. Test evaluation (once) | `export CILIA_TEST_YAML=<yolo_dir>/data_test.yaml`, then `python scripts/evaluate_test.py --campaign campaigns/main_v1` |
| 9. Tables and figures | `python scripts/make_figures.py --campaign campaigns/main_v1` |

Single searches: `python scripts/run_search.py --method tpe --repeat 0`. A smoke test with one real
training on the public `coco8-seg` set: `python scripts/smoke_train.py`. Any run that deviates from
`configs/campaign.yaml` (mock trainer, another budget, device, space or `--data`) goes to its own
`campaigns/main_v1_<trainer>_<hash>/` directory, never to `campaigns/main_v1/`.

**Same settings and code for every run of a campaign.** The first run of a campaign writes
`campaigns/<cid>/campaign_fingerprint.json`: trainer, device, `dataset_id`, a content hash of the training
data, the hashes of the config files and of `results/pilot_costs.json`, seeds, budget, search space, LLM
settings (including the task description) and a hash of the package code (the git sha is recorded as information only). Every later run of that
campaign (`run_campaign.py`, `run_search.py`, `run_references.py`) must match it exactly, otherwise it stops
with `CampaignMismatch`. In addition, the real campaign id (`main_v1`) starts runs only from a committed,
clean git tree (`DirtyTree` otherwise; git-ignored files such as `campaigns/` do not count). In practice:

- commit everything before the first run. Commits that touch only the paper or the documentation are allowed
  during the campaign, but the tree must be clean whenever a run script starts;
- do not edit code during the campaign: the code hash is checked again for every run;
- the tree is checked once per process, so start the references in the same command as the campaign (step
  6), and edit the paper only after both have finished or in a separate clone;
- development campaign ids (any other id) are exempt from the clean-tree rule. After a code change, use a
  new dev id or delete the old dev campaign directory.

**Logs.** The run scripts print every line with `flush=True` and copy it to
`campaigns/<cid>/logs/<script>_<UTC stamp>.log` (the pilot: `campaigns/_pilot/logs/`). The Ultralytics output
of each trial is in `campaigns/<cid>/<method>/r<k>/trials/<trial_id>/worker.log`. Never write logs into the
repository root. All of `campaigns/` is git-ignored.

## Viva demo

The demo never shows patient data: it uses the synthetic MockTrainer or a public dataset.

```bash
python scripts/viva_demo.py                    # local Ollama + synthetic MockTrainer, 900 GPU-s, about 1 min
python scripts/viva_demo.py --no-reflection    # the ablation
python scripts/viva_demo.py --fake-llm         # no Ollama: scripted stand-in (not intelligent)
python scripts/viva_demo.py --real-train --data ~/datasets/bbbc038/yolo_v1/data.yaml --device mps   # BBBC038v1
python scripts/viva_demo.py --real-train --data coco8-seg.yaml --device mps                        # 4 COCO images
```

For every LLM call the demo prints the action, the configuration and the latency, then the tool results,
the hypothesis, the predicted and achieved score and the lesson. It uses the same code path as the campaign
and writes `campaigns/viva_<UTC stamp>/` (git-ignored). Mock scores are synthetic and are never results.
`--real-train` trains on a tiny space (yolov8n-seg, 320 px, 3 or 5 epochs) with a 150 GPU-s budget; the
Ultralytics output goes to each trial's `worker.log`, not to the screen.

A readable page instead of the terminal (static HTML, no server; masks only for public data):

```bash
.venv/bin/python scripts/demo_ui.py quick                                  # real LLM, MockTrainer (SYNTHETIC scores), about 2 min
.venv/bin/python scripts/demo_ui.py real --budget 300                      # real LLM + real short training on public BBBC038v1
.venv/bin/python scripts/demo_ui.py show campaigns/viva_20261220-034510    # an earlier recorded run
```

`scripts/demo_bbbc038.sh` runs the same BBBC038v1 demo without the page.

Before the viva:

- Time the BBBC038v1 run once on this Mac and raise `--budget` if fewer than two trials fit. Its first run
  writes the Ultralytics disk cache (`.npy` files) next to the BBBC038 images (outside the repository).
- With `--real-train` on public data, `viva_demo.py` sets the agent's task text and the dataset id to match
  the data (BBBC038v1: cell nuclei, `bbbc038_v1`; coco8). Runs recorded before 2026-12-20 evening still used
  the cilia text; their demo page says so.

## Results

Frozen campaign `main_v1` (tag `results-v1`), mask mAP50-95 on the held-out test split (200 frames, 7 recordings),
evaluated once. Sources: `results/main_v1/tables/summary_paper.csv` and `runs.csv`. The paper PDF is not in the repository; build
it from `paper/` with `cd paper && make`. Video: `<link to be added>`.

| Method | Test mask mAP50-95, mean ± std (R = 3) | Repeats 0 / 1 / 2 | Test mask mAP50 | Selected val mask mAP50-95 | Trials per search | LLM calls per search |
|---|---|---|---|---|---|---|
| LLM + reflection | 0.193 ± 0.016 | 0.177 / 0.209 / 0.194 | 0.589 ± 0.026 | 0.342 ± 0.014 | 5.0 | 13.7 |
| LLM, no reflection | 0.192 ± 0.010 | 0.193 / 0.182 / 0.201 | 0.591 ± 0.040 | 0.318 ± 0.004 | 7.0 | 12.7 |
| Random search | 0.192 ± 0.011 | 0.204 / 0.184 / 0.187 | 0.576 ± 0.030 | 0.328 ± 0.020 | 7.7 | - |
| TPE | 0.218 ± 0.013 | 0.209 / 0.212 / 0.233 | 0.624 ± 0.047 | 0.339 ± 0.007 | 6.0 | - |
| Ref. defaults (3 seeds, outside budget) | 0.199 ± 0.019 | 0.205 / 0.177 / 0.213 | 0.607 ± 0.034 | 0.327 ± 0.004 | 1 | - |
| Ref. manual (3 seeds, outside budget) | 0.192 ± 0.011 | 0.205 / 0.184 / 0.188 | 0.609 ± 0.049 | 0.328 ± 0.016 | 1 | - |

At the same GPU-time budget the LLM agent, with or without reflection, did not beat TPE: TPE was ahead in all three
repeats, and the agents were level with random search. Validation scores were close (0.32 to 0.34) for all methods,
and every method lost about 0.12 to 0.15 from validation to test. An exploratory overnight extension (wider space
with YOLO11, one repeat, validation only) is reported separately in
[results/exploratory_v1/OVERNIGHT_SUMMARY.md](results/exploratory_v1/OVERNIGHT_SUMMARY.md); it does not change
this result.

## Data and privacy

- **The cilia data are not public.** They are patient-derived microscopy videos and frames from an earlier,
  unpublished study by one of the authors; the labels are the annotations of that study. They are not in
  this repository, and access must be requested from the authors; it is subject to the permission of that
  study's principal investigator. The cilia frames are the main dataset (`dataset_id: cilia_v1`).
- **The repository holds no patient data.** It contains no images, labels, weights, file names, or video or
  patient identifiers. `.gitignore` excludes data, image, video and weight files and `campaigns/`.
  `prepare_data.py convert` refuses an output folder inside the repository. The data scripts print and
  commit counts only (`results/data_summary.json` for the cilia data). The cilia split file
  (`splits/split_v1.csv`) holds only hashed ids and is git-ignored.
- **The LLM receives nothing derived from the data.** It runs locally and is reached only on loopback; the
  client refuses any other address and ignores proxy settings. It is sent only numbers, enum values,
  code-written text and the checked task sentence.
- **Ultralytics is isolated.** Every process that imports Ultralytics first calls
  `trainers.ultra_env.isolate_ultralytics()`: a private settings file under `~/.cache/cilia-agent/`, offline
  mode (no update checks), analytics and platform uploads off, and weights, datasets and runs outside the
  repository. The user's global Ultralytics settings are not read or changed.
- **Provenance without paths.** Manifests and the campaign fingerprint record a content hash of the data
  (relative paths and file contents), never an absolute path. Error messages about a dirty git tree give only
  the number of changed files.
- **Test evaluation console.** During `evaluate_test.py`, Ultralytics prints its dataset scan line, which
  contains the dataset folder, and would print file names of corrupt images. Do not share or screen-record
  that console; redirect it if needed (ENVIRONMENT.md).
- **Public alternative.** `scripts/prepare_bbbc038.py` converts the public BBBC038v1 nuclei benchmark (CC0
  licence) with the same leakage-aware approach (`dataset_id: bbbc038_v1`; summary in
  `results/bbbc038/data_summary.json`). It is the backup if the cilia labels are not ready in time, and the
  dataset of the viva demo. `docs/PROTOCOL.md` records which dataset the main campaign uses.

## License

AGPL-3.0 (see [LICENSE](LICENSE)). The licence is inherited from Ultralytics YOLOv8, which the trainer
imports and which is distributed under AGPL-3.0.

## Contributions

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) records who did what.
