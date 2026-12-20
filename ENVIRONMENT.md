# Environment

All work runs on **one machine**, a Mac with Apple M4 Pro: development, tests, the pilot, the main campaign,
the references, the test evaluation and the viva demo. (The Windows PC with an RTX 5070 was dropped on
2026-12-18; see the optional appendix.) Every run writes the environment it used into its `manifest.json`:
package versions, device, git sha and dirty flag, and a hashed host id. Values marked `<fill in>` must be
confirmed by the students.

## The machine

| | |
|---|---|
| Computer | Apple M4 Pro, 48 GB unified memory |
| OS | macOS 26.7.3 |
| GPU | Apple GPU through PyTorch MPS |
| `device` in `configs/campaign.yaml` | `"mps"` (the default of every script; no `--device` needed) |
| Python / package manager | 3.12.13 / uv 0.11.11 |
| PyTorch | 2.16.0 (PyPI wheel, includes MPS) |
| Free disk for `campaigns/` | checked by `check_env.py` (wants at least 20 GB; 52 GB free on 2026-12-18) |

What MPS means for the experiment:

- **FP32 throughout.** Ultralytics switches AMP off on MPS (`check_amp`), so training runs in fp32;
  `applied_args.effective_amp` records `false`. Validation and test evaluation run in FP32 on every device
  (`validate_weights` passes `quantize=None`).
- **No dataloader workers.** Ultralytics sets `workers=0` on MPS and CPU, for training and for validation.
  The `workers` value in `configs/fixed_train_args.yaml` therefore has no effect on this machine.
- **Not bit-reproducible.** `deterministic: true` only makes PyTorch warn where no deterministic kernel
  exists, and `index_put_with_accumulate_mps` has none. Seeds make runs paired, not identical.
- **`overlap_mask: false` is needed for speed.** With the Ultralytics default (`true`), in-training validation
  of BBBC038v1 took about 82 s per epoch against about 12 s of training; with `false` it took 2.6 s, with the
  same accuracy (PROTOCOL.md, Section 5).
- **Unified memory.** The LLM (6.6 GB) and YOLO share memory and the GPU. The GPU guard therefore still waits
  until Ollama has unloaded the model before every trial. `nvidia-smi` does not exist on the Mac, so the
  guard logs `gpu_memory: null`.

## Pinned software (verified on this machine, 2026-12-18)

| Component | Version | Note |
|---|---|---|
| Python | 3.12.13 | `requires-python >= 3.11` |
| ultralytics | 8.4.239 | pinned in `pyproject.toml` (`train` extra); `trainers/_train_worker.py` copies parts of its internals, so re-verify them before any upgrade |
| optuna | 5.1.0 | pinned in `pyproject.toml` |
| torch / torchvision | 2.16.0 / 0.29.2 | PyPI wheels |
| numpy, pandas, matplotlib, pydantic, httpx | 2.5.5, 3.1.2, 3.11.2, 2.14.4, 0.29.0 | lower bounds only in `pyproject.toml` |
| pillow, imagehash, pyyaml | 13.0.0, 5.0.3, 6.0.5 | lower bounds only |
| pytest, ruff | 9.2.0, 0.17.8 | `dev` extra |
| Ollama server | **0.40.21** | do not auto-update during the project |
| LLM | `qwen3.5:9b-q4_K_M`, digest prefix **`56671c2ab938`** (6.6 GB) | checked before every LLM search |

To record the exact package set, run `uv pip freeze --python .venv/bin/python`.

## Setup

```bash
cd cilia-agent
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[train,dev]"
.venv/bin/python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"   # ... True
.venv/bin/python scripts/check_env.py
```

**Ultralytics settings and downloads.** Every process that imports Ultralytics first calls
`trainers.ultra_env.isolate_ultralytics()`. It sets `YOLO_OFFLINE=1` and a private `YOLO_CONFIG_DIR`, turns
analytics (`sync`) and platform uploads off, and points the Ultralytics directories outside the repository:

| What | Where (default; `CILIA_CACHE_DIR` replaces `~/.cache/cilia-agent`) |
|---|---|
| private Ultralytics settings | `~/.cache/cilia-agent/ultralytics/Ultralytics/settings.json` |
| pretrained weights (`yolov8n-seg.pt`, `yolov8s-seg.pt`) | `~/.cache/cilia-agent/weights/` |
| auto-downloaded datasets (`coco8-seg`) | `~/.cache/cilia-agent/datasets/` |
| other Ultralytics runs, stand-alone validations | `~/.cache/cilia-agent/runs/` |
| `smoke_train.py` outputs | `~/.cache/cilia-agent/smoke/<timestamp>/` |

The global Ultralytics settings file (`~/Library/Application Support/Ultralytics/settings.json`) is neither
read nor changed. Pretrained weights are still downloaded once if missing; the pilot's warm-up trials do
this before any measurement.

## Ollama

1. **Install exactly 0.40.21.** Download the macOS app from the Ollama GitHub releases page (tag `v0.40.21`).
   The app can update itself: do not accept update prompts until the project is finished, and switch
   automatic updates off if the app offers that setting. `ollama --version` must print 0.40.21.
2. **Pull and verify the model.**
   ```bash
   ollama pull qwen3.5:9b-q4_K_M
   ollama list            # the ID column for qwen3.5:9b-q4_K_M must start with 56671c2ab938
   ```
   The campaign also checks the digest itself (`expected_digest_prefix` in `configs/campaign.yaml`) and
   refuses to start an LLM search on a mismatch.
3. **Loopback only.** Ollama listens on `127.0.0.1:11434` by default, and it must stay that way.
   - Do not set `OLLAMA_HOST` at all: not in the shell, not in `~/.zshrc`, not with `launchctl setenv`.
     `echo $OLLAMA_HOST` and `launchctl getenv OLLAMA_HOST` must both print nothing. `check_env.py` reports
     FAIL for a non-loopback `OLLAMA_HOST` in either place.
   - If the app has a setting "Expose Ollama to the network", keep it off.
   - `lsof -nP -iTCP:11434 -sTCP:LISTEN` must show `127.0.0.1:11434` and nothing else. `check_env.py`
     also probes the machine's network addresses and must report "answers on loopback only".
   - The client in `agent/llm_client.py` refuses any `base_url` that is not 127.0.0.1, localhost or ::1, and
     it ignores proxy environment variables and macOS proxy settings (`trust_env=False`).
4. **The app must be running** (menu-bar icon) during every LLM search. If the server cannot be reached,
   times out or returns a server error during a decision or a reflection, the run is marked
   `llm_server_failure` and must be redone (Troubleshooting).
5. **`keep_alive: 0`.** The model is unloaded after every call so that YOLO gets the whole GPU. Each call
   therefore pays about 1-1.6 s to reload the model, which is part of the uncharged LLM time. Before every
   trial the GPU guard polls `/api/ps`. After 5 s it asks Ollama to unload, and after 60 s it stops with
   `GPUBusy`. Do not use Ollama for anything else while the campaign runs.

## Data

| Variable | Points to | When to set it |
|---|---|---|
| `CILIA_DATA_YAML` | the training `data.yaml` (train/val only, no `test` key) | before the pilot and the campaign |
| `CILIA_TEST_YAML` | the matching `data_test.yaml` | **only** in the shell that runs `evaluate_test.py`, after the freeze |
| `CILIA_CACHE_DIR` (optional) | where pretrained weights, `coco8-seg` and the Ultralytics settings go | default `~/.cache/cilia-agent` (outside the repo) |
| `BBBC038_ROOT` (optional, tests) | the BBBC038 download root for the slow read-only layout test | default `~/datasets/bbbc038` |

| Dataset | `dataset_id` | Files on this Mac |
|---|---|---|
| Cilia frames (main, private) | `cilia_v1` | written by `scripts/prepare_data.py convert --out <yolo_dir>`; `<yolo_dir>` must be outside the repository, and its path is never written into the repository |
| BBBC038v1 (public backup, viva demo) | `bbbc038_v1` | `~/datasets/bbbc038/yolo_v1/data.yaml` (no test key) and `~/datasets/bbbc038/yolo_v1/data_test.yaml` |

```bash
export CILIA_DATA_YAML=/absolute/path/to/<yolo_dir>/data.yaml     # current shell only
```

- Do not put `CILIA_TEST_YAML` into `~/.zshrc` or any other profile. It stays unset until the selections are
  frozen. The trainer refuses a training yaml that contains a `test` key, and `check_env.py` checks this too.
- `check_env.py` warns if the class name in the data yaml does not fit `dataset_id` (`cilia` for `cilia_*`,
  `nucleus` for `bbbc038_*`).
- `cache: disk` makes Ultralytics write `.npy` files next to the images of the dataset (outside the
  repository). The pilot's warm-up trials build this cache, so no search pays for it. The data fingerprint
  ignores these files.
- **Switching the main campaign to BBBC038v1** (only as decided in PROTOCOL.md, Section 0): set
  `dataset_id: bbbc038_v1` and `llm.task_description` to the BBBC038 sentence given in the comment of
  `configs/campaign.yaml`, point `CILIA_DATA_YAML` at the BBBC038 `data.yaml`, and rerun
  `scripts/pilot_costs.py --force`.

## Overnight checklist (macOS)

Before the pilot and before every night of the campaign:

1. **Power adapter connected.** `caffeinate -s` holds only on AC power.
2. **Wrap the run in `caffeinate -dimsu`**, which keeps the display, the system and the disk awake for as
   long as the command runs:
   ```bash
   caffeinate -dimsu sh -c 'python scripts/run_campaign.py && python scripts/run_references.py'
   ```
3. **Do not close the lid**, unless the Mac runs in clamshell mode (external display, keyboard or mouse and
   power connected). A closed lid otherwise puts the Mac to sleep despite `caffeinate`.
4. **Avoid heavy GPU use** on the Mac while the campaign runs: no other training, video export, games or
   GPU-heavy browser tabs. The budget is charged in wall-clock seconds, so any other load inflates the cost
   of a trial. Leave the vents free, keep the same energy mode as in the pilot, and keep Low Power Mode off.
5. **The Ollama app is running**, `ollama ps` lists no loaded model, and `lsof -nP -iTCP:11434 -sTCP:LISTEN`
   shows only `127.0.0.1:11434`.
6. **No `OLLAMA_HOST`**: `echo $OLLAMA_HOST` and `launchctl getenv OLLAMA_HOST` both print nothing.
7. **No restarts overnight**: postpone macOS updates (System Settings > General > Software Update) and quit
   apps that could ask for a restart.
8. `python scripts/check_env.py` shows no FAIL. Read every WARN, especially those about the pilot file, the
   fixed training args and the git state.
9. Run the tests:
   - `python -m pytest -m "not slow and not ollama"` (fast)
   - `python -m pytest -m ollama` (live LLM)
   - `python -m pytest -m slow` (real 1-epoch and 3-epoch trainings on `coco8-seg`)
10. `CILIA_DATA_YAML` is set in this shell and `CILIA_TEST_YAML` is not.
11. Code, configs and `results/pilot_costs.json` are committed and tagged `protocol-v1`, and
    `git status --porcelain` prints nothing. The real campaign refuses a dirty tree; do not commit again
    until the campaign and the references are finished (README, "Same settings and code").

To follow a running campaign, use `tail -f` on the newest file in `campaigns/main_v1/logs/`.

## Expected run times

Measured on the M4 Pro:

| Task | Time |
|---|---|
| `pytest -m "not slow and not ollama"` | about 20 s (182 tests at `protocol-v1`, 260 on 2026-12-20) |
| `pytest -m ollama` (6 tests, live qwen3.5:9b) | a few minutes (3-4 min before the prompt changes of 2026-12-18) |
| `pytest -m slow` (3 tests, after the first download) | about 12 s |
| One LLM call (decision or reflection) | 6-13 s, including 1-1.6 s model reload |
| One 1800 GPU-s LLM search on the MockTrainer | 8-16 LLM calls, about 1.5-2.5 min of LLM time |
| `viva_demo.py` with Ollama, 900 synthetic GPU-s | about 1 min (3-4 trials) |
| `run_campaign.py --trainer mock --fake-llm` | seconds |
| coco8-seg, yolov8n-seg, 320 px (slow tests) | 1 epoch: 4 s per trial; 3 epochs: 5 s per trial |
| BBBC038v1, yolov8n-seg, 512 px, `overlap_mask: false` | about 12 s training and 3.1-3.6 s validation + checkpoint per epoch; re-validation of `best.pt` 2.5 s; end-of-run reserve 15.4 s |

The figures for the real data are **open** until the cilia pilot has run. Replace them with measured values:

| Task | Estimate | Measured |
|---|---|---|
| Pilot (`pilot_costs.py`: 2 warm-ups + 4 model x size pairs of 3 epochs) | 10-30 min, depending on the data | `<fill in>` |
| Campaign: 12 searches x 2400 GPU-s, plus LLM time (about 20-40 min) and the uncharged GPU-guard waits | about 8.3-8.7 h | `<fill in>` |
| References: 6 trainings of yolov8s-seg@640 for 50 epochs (cap 3 h each) | 300 x (pilot seconds per epoch of `yolov8s-seg@640`) + overhead | `<fill in>` |
| Test evaluation (18 selections, one validation pass each) | under 10 min | `<fill in>` |
| `make_figures.py` | under 1 min | `<fill in>` |

If the campaign and the references do not fit into one night, run them on two nights with the same command
(finished runs are skipped). The git tree must stay clean and on the same commit in between. After a crash or
reboot, run the same command again.

## Troubleshooting

| Symptom | Cause / action |
|---|---|
| `DirtyTree` | The real campaign found uncommitted changes (the message gives only their number; see `git status`). Before the campaign: commit them. During the campaign: stash them, never commit. |
| `CampaignMismatch` | Settings, data content or code differ from `campaigns/<cid>/campaign_fingerprint.json` (the message lists the keys). Restore them, or start a new campaign id and log it in the PROTOCOL deviations log. |
| `RunIncomplete: half-finished runs` | Rerun with `--restart-run`. The partial run is moved to `campaigns/<cid>/_aborted/`; log it in the deviations log. |
| Ollama outage during an LLM search | The manifest status becomes `llm_server_failure`, `search_result.json` is renamed to `search_result.server_failure.json` and the script stops. Start the Ollama app, run `check_env.py`, then rerun with `--restart-run`. |
| `GPUBusy` | Another Ollama client keeps a model loaded. Stop it (`ollama ps`), then rerun. |
| `TrainerBroken` (3 crashed trials in a row) | Data folder missing, MPS error and so on. See `worker.log` in the trial directories. |
| `WARN ... smaller batch than requested` | Ultralytics halved the batch after an out-of-memory error. Before `protocol-v1`: set `batch: 8` in `fixed_train_args.yaml` and `FIXED_BATCH = 8` in `agent/prompts.py`, then `pilot_costs.py --force`. |
| `check_env.py`: FAIL `OLLAMA_HOST=...` | `launchctl unsetenv OLLAMA_HOST`, remove it from the shell profile, quit and restart the Ollama app. |
| `RuntimeError: isolate_ultralytics() must be called before ultralytics is imported` | Some code imported Ultralytics before isolating it (for example an ad-hoc script). Call `cilia_agent.trainers.ultra_env.isolate_ultralytics()` first. |
| Validation is very slow on MPS | `overlap_mask` is not `false` in `fixed_train_args.yaml` (`check_env.py` warns). |
| Ultralytics console output during `evaluate_test.py` | It contains the dataset folder and may contain file names. Do not share it; if needed, redirect it into `campaigns/main_v1/logs/` (`... > campaigns/main_v1/logs/evaluate_test.log 2>&1`). |

## Appendix (optional, not used for results): Windows with an NVIDIA GPU

The project no longer uses a CUDA machine. The code stays cross-platform, so a CUDA run is possible for
development, but it is a different `device` and therefore always a separate campaign id; its numbers are
never mixed with the Mac's.

```powershell
uv venv --python 3.12 .venv
# RTX 50xx (Blackwell, sm_120) needs a CUDA 12.8+ build of torch; install it FIRST (check pytorch.org)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e ".[train,dev]"
.venv\Scripts\python scripts\check_env.py --device 0    # must report sm_120 kernels and loopback only
```

On Windows keep "Expose Ollama to the network" off, check the listener with `netstat -ano | findstr :11434`,
keep the clone path short (trial directories are nested deeply), and set `workers: 2` if the dataloader
stalls. On CUDA, AMP is on, and `nvidia-smi` is used by the GPU guard and `check_env.py`.
