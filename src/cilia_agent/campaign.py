"""Campaign layer: turns configs/campaign.yaml into runs ``campaigns/<cid>/<method>/r<repeat>/``.

What lives here and why:
- ``build_trainer`` / ``build_client`` / ``build_searcher`` are the only place where config values become
  objects, so every method gets the same trainer, budget rules and seeds. The search loop itself is
  ``core.runner.run_search`` and is not duplicated here.
- ``run_one`` (one search) and ``run_reference`` (one fixed reference training) write a ``manifest.json``
  with the provenance of the run: environment, git state, config hashes, space version, LLM digest.
- ``run_campaign`` runs repeats x methods with the block order rotated by one per repeat, so no method is
  always first (e.g. on a cold GPU or a freshly started Ollama). It is resumable: finished runs are skipped,
  and a half-finished run is never silently continued (``restart_run`` moves it aside first).
- ``GuardedTrainer`` makes sure Ollama has unloaded its model before every trial, so YOLO has the whole GPU.

Development runs never mix with the real campaign: any deviation from campaign.yaml (mock trainer, another
budget, device or search space) gets its own campaign id (``dev_campaign_id``), and resuming a run with
different settings than it was started with is refused (``CampaignMismatch``).

Campaign-level fingerprint: the first run of a campaign writes ``campaigns/<cid>/campaign_fingerprint.json``
(trainer, device, dataset id, data CONTENT fingerprint, config hashes, seeds, budget, space, LLM settings, git
sha and a hash of the package code). Every later run of that campaign (run_campaign, run_search,
run_references) must match it, so all runs of one campaign provably ran under identical settings and code.
The real campaign (``campaign_id`` of campaign.yaml) also refuses to start a run on a dirty git tree, so the
recorded git sha IS the code that ran; development ids are exempt.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent.cost_model import CostModel
from .agent.llm_client import LLMError, OllamaClient
from .agent.llm_searcher import LLMSearcher
from .agent.prompts import clean_task_description
from .core.budget import BudgetLedger
from .core.env_info import git_state
from .core.protocols import Searcher, Trainer
from .core.runner import run_fixed, run_search, sampler_seed
from .core.space import SearchSpace
from .core.store import append_jsonl, read_json, read_jsonl, write_json
from .core.types import (
    SCHEMA_VERSION,
    SEARCH_METHODS,
    SearchResult,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)
from .data.fingerprint import DataFingerprintError, canonical_sha256
from .data.fingerprint import data_fingerprint as data_content_fingerprint
from .searchers.fixed import Reference
from .searchers.random_search import RandomSearcher
from .searchers.tpe import TPESearcher
from .trainers.mock import MockTrainer
from .trainers.ultralytics_trainer import UltralyticsTrainer

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
CAMPAIGNS_DIR = ROOT / "campaigns"
RESULTS_DIR = ROOT / "results"


def _path_from_env(var: str, default: Path) -> Path:
    """``$var`` (relative paths are relative to the repo root) or ``default`` when it is unset or empty."""
    value = os.environ.get(var, "").strip()
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


# The agents' cost model. CILIA_PILOT_COSTS selects another pilot file for a separate campaign with another
# search space (e.g. results/exploratory_v1/pilot_costs.json); unset = the v1 file. The file's sha256 is in
# the campaign fingerprint, so resuming a campaign with the wrong pilot file is refused.
PILOT_COSTS = _path_from_env("CILIA_PILOT_COSTS", RESULTS_DIR / "pilot_costs.json")
SPACE_FILE = CONFIG_DIR / "search_space.yaml"
CONFIG_FILES = (
    "campaign.yaml",
    "search_space.yaml",
    "augmentation_profiles.yaml",
    "fixed_train_args.yaml",
    "references.yaml",
)
LLM_METHODS = ("llm_reflection", "llm_no_reflection")
DEFAULT_REFERENCE_CAP_SECONDS = 3 * 3600.0
CAMPAIGN_FINGERPRINT_FILE = "campaign_fingerprint.json"

Log = Callable[[str], None]


class CampaignError(RuntimeError):
    """Base class: the campaign cannot (safely) continue; the message says what to do."""


class RunIncomplete(CampaignError):
    """A run directory exists without search_result.json (crash, reboot, Ctrl+C)."""


class CampaignMismatch(CampaignError):
    """A finished run was made with other settings than the current ones."""


class GPUBusy(CampaignError):
    """Ollama still holds a model in memory, so training would share the GPU."""


class TrainerBroken(CampaignError):
    """Several trials in a row crashed: the environment, not the configuration, is at fault."""


class DirtyTree(CampaignError):
    """The real campaign must run from a committed tree, so the recorded git sha is the code that ran."""


# ------------------------------------------------------------------------------------------- configuration
class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama"] = "ollama"
    base_url: str
    model: str
    expected_digest_prefix: str | None = None
    think: bool = False
    keep_alive: int | str = 0
    num_ctx: int = 16384
    options: dict[str, Any] = Field(default_factory=dict)
    max_turns_per_decision: int = 6
    max_repairs: int = 2
    memory_max_lessons: int = 8
    lesson_max_chars: int = 280
    request_timeout_seconds: float = 300
    # the dataset/task sentence of the agent's system prompt (agent/prompts.py); part of the LLM settings and
    # therefore of the campaign fingerprint
    task_description: str = Field(min_length=1)
    # exploratory extension (both off by default = the v1 agent): show a numeric curve diagnosis of the
    # latest and best trials in every state message, and ask once per decision for a get_trial_curve call
    # before a run_trial is accepted (the nudge does not count as a repair and never fails a decision)
    diagnostics_in_state: bool = False
    require_curve_before_run: bool = False

    @field_validator("task_description")
    @classmethod
    def _plain_task_text(cls, v: str) -> str:
        clean_task_description(v)  # raises for empty, over-long or path-like text (it reaches the LLM)
        return v


class TPESettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_startup_trials: int = 3
    multivariate: bool = True


class CampaignConfig(BaseModel):
    """configs/campaign.yaml. extra="forbid": a typo in the yaml must fail, not silently use a default."""

    model_config = ConfigDict(extra="forbid")

    campaign_id: str
    dataset_id: str = Field(min_length=1)  # e.g. "cilia_v1" or "bbbc038_v1"; part of the campaign fingerprint
    methods: list[str]
    repeats: int
    budget_gpu_seconds: float
    min_trial_seconds: float
    hard_kill_margin_seconds: float = 60
    seed_base: int
    trainer: Literal["mock", "ultralytics"]
    device: str
    data_yaml_env: str = "CILIA_DATA_YAML"
    tpe: TPESettings = Field(default_factory=TPESettings)
    llm: LLMSettings

    @field_validator("device", mode="before")
    @classmethod
    def _device_as_text(cls, v: Any) -> str:
        return str(v)  # `device: 0` in yaml is an int

    @field_validator("methods")
    @classmethod
    def _known_methods(cls, v: list[str]) -> list[str]:
        unknown = [m for m in v if m not in SEARCH_METHODS]
        if unknown or len(set(v)) != len(v):
            raise ValueError(f"methods must be distinct names from {list(SEARCH_METHODS)}, got {v}")
        return v


def load_config(path: str | Path = CONFIG_DIR / "campaign.yaml") -> CampaignConfig:
    return CampaignConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def with_overrides(
    cfg: CampaignConfig,
    *,
    trainer: str | None = None,
    device: str | None = None,
    budget: float | None = None,
    min_trial: float | None = None,
) -> CampaignConfig:
    """campaign.yaml values replaced by command-line overrides (None = keep)."""
    update = {
        "trainer": trainer,
        "device": device,
        "budget_gpu_seconds": budget,
        "min_trial_seconds": min_trial,
    }
    return cfg.model_copy(update={k: v for k, v in update.items() if v is not None})


def _short_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:6]


def _id_settings(cfg: CampaignConfig, space: SearchSpace) -> dict[str, Any]:
    return {
        "trainer": cfg.trainer,
        "device": cfg.device if cfg.trainer == "ultralytics" else None,  # irrelevant for the mock
        "budget": cfg.budget_gpu_seconds,
        "min_trial": cfg.min_trial_seconds,
        "space": space.version(),
        "llm": cfg.llm.model,
    }


def dev_campaign_id(
    cfg: CampaignConfig, base: CampaignConfig, space: SearchSpace, *, deviations: dict[str, Any] | None = None
) -> str:
    """``base.campaign_id`` if nothing deviates from campaign.yaml (``base``) and the shared search space,
    else ``<id>_<trainer>_<hash of the settings>``. ``deviations`` adds what the config cannot show (a
    scripted LLM, a --data override). Deterministic, so the same dev run can be resumed, and a mock or
    quick-test run can never be skipped over as if it were a run of the real campaign."""
    current = _id_settings(cfg, space) | (deviations or {})
    if current == _id_settings(base, SearchSpace.from_yaml(SPACE_FILE)):
        return cfg.campaign_id
    return f"{cfg.campaign_id}_{cfg.trainer}_{_short_hash(current)}"


# ------------------------------------------------------------------------------------------- builders
def build_trainer(
    cfg: CampaignConfig,
    kind: str | None = None,
    *,
    data_yaml: str | Path | None = None,
    device: str | None = None,
) -> Trainer:
    """``mock`` (synthetic, instant) or ``ultralytics`` (real training of the data yaml named by the env var
    ``cfg.data_yaml_env``, or ``data_yaml``, which may also be an Ultralytics built-in like coco8-seg.yaml)."""
    kind = kind or cfg.trainer
    if kind == "mock":
        return MockTrainer(write_weights=True)
    if kind != "ultralytics":
        raise ValueError(f"unknown trainer {kind!r}; use 'mock' or 'ultralytics'")
    data = data_yaml or os.environ.get(cfg.data_yaml_env)
    if not data:
        raise CampaignError(
            f"no training data: set the environment variable {cfg.data_yaml_env} to the data.yaml written by "
            "scripts/prepare_data.py (train/val only), or pass --data"
        )
    # only a bare --data name may be an Ultralytics built-in (coco8-seg.yaml); a missing file is a typo
    if not Path(data).expanduser().is_file() and (data_yaml is None or Path(data).name != str(data)):
        raise CampaignError(f"training data yaml not found (check {cfg.data_yaml_env} / --data)")
    return UltralyticsTrainer(
        data,
        device=device or cfg.device,
        fixed_args_path=CONFIG_DIR / "fixed_train_args.yaml",
        aug_profiles_path=CONFIG_DIR / "augmentation_profiles.yaml",
        hard_kill_margin_seconds=cfg.hard_kill_margin_seconds,
    )


def build_client(cfg: CampaignConfig) -> OllamaClient:
    llm = cfg.llm
    return OllamaClient(  # refuses any non-loopback base_url
        llm.base_url,
        llm.model,
        think=llm.think,
        keep_alive=llm.keep_alive,
        num_ctx=llm.num_ctx,
        options=llm.options,
        timeout_seconds=llm.request_timeout_seconds,
        expected_digest_prefix=llm.expected_digest_prefix,
    )


def cost_model() -> CostModel:
    """The shared pilot measurement if it exists (one file for both LLM variants), else built-in defaults."""
    return CostModel.from_pilot(PILOT_COSTS if PILOT_COSTS.exists() else None)


def build_searcher(
    method: str, space: SearchSpace, repeat: int, cfg: CampaignConfig, client: Any = None
) -> Searcher:
    """A NEW searcher per (method, repeat): no state (TPE study, lesson memory) crosses runs."""
    seed = sampler_seed(cfg.seed_base, repeat)  # same sampler seed for every method of a repeat
    if method == "random":
        return RandomSearcher(space, seed=seed)
    if method == "tpe":
        return TPESearcher(
            space, seed=seed, n_startup_trials=cfg.tpe.n_startup_trials, multivariate=cfg.tpe.multivariate
        )
    if method in LLM_METHODS:
        return LLMSearcher(
            space,
            client if client is not None else build_client(cfg),
            reflection=method == "llm_reflection",
            seed=seed,
            cost_model=cost_model(),
            max_turns=cfg.llm.max_turns_per_decision,
            max_repairs=cfg.llm.max_repairs,
            memory_max_lessons=cfg.llm.memory_max_lessons,
            lesson_max_chars=cfg.llm.lesson_max_chars,
            task_description=cfg.llm.task_description,
            diagnostics_in_state=cfg.llm.diagnostics_in_state,
            require_curve_before_run=cfg.llm.require_curve_before_run,
        )
    raise ValueError(f"unknown search method {method!r}; choose one of {list(SEARCH_METHODS)}")


# ------------------------------------------------------------------------------------------- GPU guard
def nvidia_smi_memory() -> list[dict[str, int]] | None:
    """Used/total MiB per NVIDIA GPU, or None where nvidia-smi does not exist (macOS) or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            rows.append({"index": int(parts[0]), "used_mib": int(parts[1]), "total_mib": int(parts[2])})
    return rows


class GuardedTrainer:
    """Wraps a trainer. Before each trial: wait until Ollama holds no model (keep_alive=0 should already have
    unloaded it; after ``unload_after_seconds`` we ask explicitly), then log GPU memory and train.

    The wait happens before the inner trainer starts its clock, so it is never charged to the GPU budget.
    If a model is still loaded after ``wait_seconds`` we refuse to train (GPUBusy): sharing the GPU would
    inflate GPU seconds and could cause OOM, i.e. silently change the experiment.
    After ``max_consecutive_errors`` trials in a row that crashed with an exception (not OOM, not timeout)
    the environment is broken (missing data, driver error), not the configs: we stop (TrainerBroken) instead
    of letting an unattended night fill the results with failed trials.
    """

    def __init__(
        self,
        inner: Trainer,
        ollama: Any,
        *,
        log_path: Path | None = None,
        wait_seconds: float = 60.0,
        unload_after_seconds: float = 5.0,
        poll_seconds: float = 1.0,
        gpu_memory: Callable[[], Any] = nvidia_smi_memory,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        max_consecutive_errors: int = 3,
    ):
        self.inner = inner
        self.max_consecutive_errors = max_consecutive_errors
        self._errors = 0
        self.kind = inner.kind  # trial records show the real trainer kind
        self.ollama = ollama  # anything with loaded_models() and unload(name)
        self.log_path = log_path
        self.wait_seconds = wait_seconds
        self.unload_after_seconds = unload_after_seconds
        self.poll_seconds = poll_seconds
        self.gpu_memory = gpu_memory
        self.sleep = sleep
        self.clock = clock

    def _loaded(self) -> list[str] | None:
        try:
            return self.ollama.loaded_models()
        except LLMError:
            return None  # server not running: it holds no GPU memory either

    def ensure_gpu_free(self) -> dict[str, Any]:
        t0 = self.clock()
        unload_requested = False
        while True:
            loaded = self._loaded()
            waited = self.clock() - t0
            if not loaded:
                break
            if waited >= self.wait_seconds:
                raise GPUBusy(
                    f"Ollama still holds {loaded} after {waited:.0f} s; stop other Ollama clients and resume"
                )
            if not unload_requested and waited >= self.unload_after_seconds:
                for name in loaded:
                    try:
                        self.ollama.unload(name)
                    except LLMError:
                        pass  # keep polling; GPUBusy is raised at the deadline
                unload_requested = True
            self.sleep(self.poll_seconds)
        return {
            "ollama_reachable": loaded is not None,
            "waited_seconds": round(waited, 2),
            "unload_requested": unload_requested,
            "gpu_memory": self.gpu_memory(),
        }

    def run_trial(
        self,
        config: TrialConfig,
        max_gpu_seconds: float,
        seed: int,
        *,
        trial_dir: Path,
        overrides: dict[str, Any] | None = None,
    ) -> TrainResult:
        info = self.ensure_gpu_free()
        if self.log_path is not None:
            append_jsonl(self.log_path, {"t": _now(), "trial_id": Path(trial_dir).name, **info})
        result = self.inner.run_trial(config, max_gpu_seconds, seed, trial_dir=trial_dir, overrides=overrides)
        self._errors = self._errors + 1 if result.status is TrialStatus.FAILED_ERROR else 0
        if self._errors >= self.max_consecutive_errors:
            raise TrainerBroken(
                f"{self._errors} trials in a row crashed ({result.error}); see worker.log in the trial directories"
            )
        return result


def guard_trainer(trainer: Trainer, cfg: CampaignConfig, client: Any, out_dir: Path) -> Trainer:
    """Real training always gets the guard (also for Random/TPE: an earlier LLM run may still hold the GPU).
    A mock run only gets it with a real Ollama client, where it is cheap and shows the mechanism."""
    if isinstance(client, OllamaClient):
        probe = client
    elif trainer.kind != "mock":
        probe = build_client(cfg)
    else:
        return trainer
    return GuardedTrainer(trainer, probe, log_path=out_dir / "gpu_guard.jsonl")


# ------------------------------------------------------------------------------------------- provenance
def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config_hashes() -> dict[str, str]:
    return {name: sha256_file(CONFIG_DIR / name) for name in CONFIG_FILES if (CONFIG_DIR / name).exists()}


def _inner(trainer: Trainer) -> Any:
    return getattr(trainer, "inner", trainer)


def data_summary(trainer: Trainer) -> dict[str, Any] | None:
    """Content fingerprint of the training data (train + val images and labels; see data.fingerprint), or
    ``{"builtin": name}`` for an Ultralytics built-in dataset, or None for the mock trainer. Never a path."""
    data = getattr(_inner(trainer), "data", None)
    if data is None:
        return None
    p = Path(data)
    if not p.is_file():
        return {"builtin": p.name}
    try:
        return data_content_fingerprint(p, ("train", "val"))
    except DataFingerprintError as e:
        raise CampaignError(f"training data: {e}") from e


def data_fingerprint(trainer: Trainer) -> str | None:
    """The data content sha256 (independent of where the dataset lives), ``builtin:<name>``, or None."""
    summary = data_summary(trainer)
    if summary is None:
        return None
    return f"builtin:{summary['builtin']}" if "builtin" in summary else summary["sha256"]


def code_fingerprint() -> str:
    """sha256 over the sorted (relative path, sha256) of src/cilia_agent/**/*.py, line endings normalised
    (a Windows checkout hashes the same). Recomputed for every run (milliseconds): the training worker
    imports the code afresh for each trial, so an edit during a campaign must stop it."""
    pkg = Path(__file__).resolve().parent
    entries = sorted(
        (p.relative_to(pkg).as_posix(), hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        for p in pkg.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    return canonical_sha256(entries)


def working_tree_changes(repo: Path = ROOT) -> list[str] | None:
    """``git status --porcelain`` lines (modified, staged and untracked files; git-ignored files such as
    campaigns/ do not count), or None if git is missing or ``repo`` is not a git repository."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repo,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def is_dev_campaign(campaign_id: str, cfg: CampaignConfig) -> bool:
    """Every id other than campaign.yaml's ``campaign_id`` is a development campaign."""
    return campaign_id != cfg.campaign_id


_CLEAN_TREE_CHECKED: set[Path] = set()  # campaign dirs whose tree check passed in this process


def require_clean_tree(campaign_id: str, campaign_dir: Path | None = None) -> None:
    """The real campaign starts only from a committed tree (ignored files do not count). Checked once per
    process and campaign (run_campaign, run_search or run_references starting): a later edit of, say, the
    paper must not stop an overnight campaign; an edit of the code does (``code_sha256`` is re-checked for
    every run), and so does any config in the fingerprint."""
    key = Path(campaign_dir).resolve() if campaign_dir is not None else Path(campaign_id)
    if key in _CLEAN_TREE_CHECKED:
        return
    changes = working_tree_changes()
    if changes is None:
        raise DirtyTree(
            f"{campaign_id}: cannot read the git state (git missing or not a repository); the real campaign "
            "must run from a committed tree"
        )
    if changes:  # only the count: an untracked file name could be sensitive
        raise DirtyTree(
            f"{campaign_id}: the git tree has {len(changes)} uncommitted change(s) (see `git status`); commit "
            "or stash them before running the real campaign, so the manifests record the code that ran"
        )
    _CLEAN_TREE_CHECKED.add(key)


def campaign_fingerprint(cfg: CampaignConfig, space: SearchSpace, trainer: Trainer) -> dict[str, Any]:
    """Everything that must be identical for ALL runs of one campaign (searches and references)."""
    hashes = config_hashes()
    return {
        "trainer": trainer.kind,
        "device": getattr(_inner(trainer), "device", None),
        "dataset_id": cfg.dataset_id,
        "data": data_fingerprint(trainer),
        "fixed_train_args": hashes.get("fixed_train_args.yaml"),
        "augmentation_profiles": hashes.get("augmentation_profiles.yaml"),
        "references": hashes.get("references.yaml"),
        "seed_base": cfg.seed_base,
        "budget": cfg.budget_gpu_seconds,
        "min_trial": cfg.min_trial_seconds,
        "space": space.version(),
        "hard_kill_margin": cfg.hard_kill_margin_seconds,
        "llm": cfg.llm.model_dump(),  # incl. model, digest, decoding options and task_description
        "pilot_costs": sha256_file(PILOT_COSTS) if PILOT_COSTS.exists() else None,  # the agents' cost model
        "tpe": cfg.tpe.model_dump(),
        # the code itself, not the commit: committing paper/docs edits during an overnight campaign must not
        # block the later runs (references, resumes); the git sha is recorded per manifest for information
        "code_sha256": code_fingerprint(),
    }


def _has_runs(campaign_dir: Path) -> bool:
    return any(p.is_dir() for p in campaign_dir.glob("*/r*"))


def check_campaign(
    cfg: CampaignConfig,
    space: SearchSpace,
    trainer: Trainer,
    campaign_id: str,
    campaigns_dir: Path,
    *,
    starting: bool,
) -> str:
    """Compare with campaigns/<cid>/campaign_fingerprint.json (CampaignMismatch on any difference); when a run
    is about to start, require a clean tree for the real campaign and write the file if it does not exist
    yet. Returns the fingerprint's sha256, which every manifest records."""
    fingerprint = campaign_fingerprint(cfg, space, trainer)
    campaign_dir = Path(campaigns_dir) / campaign_id
    path = campaign_dir / CAMPAIGN_FINGERPRINT_FILE
    if path.exists():
        old = read_json(path).get("fingerprint", {})
        diff = sorted(k for k in set(old) | set(fingerprint) if old.get(k) != fingerprint.get(k))
        if diff:
            raise CampaignMismatch(
                f"campaign {campaign_id} was started with other settings or code ({', '.join(diff)}); restore "
                "them, or use another --campaign-id (or bump campaign_id in configs/campaign.yaml) instead of "
                "mixing settings in one campaign"
            )
    elif _has_runs(campaign_dir):
        raise CampaignMismatch(
            f"campaign {campaign_id} has runs but no {CAMPAIGN_FINGERPRINT_FILE} (made by older code); use "
            "another --campaign-id"
        )
    if starting and not is_dev_campaign(campaign_id, cfg):
        require_clean_tree(campaign_id, campaign_dir)
    if starting and not path.exists():
        git = git_state(ROOT)
        write_json(
            path,
            {
                "schema": "campaign_fingerprint/1",
                "campaign_id": campaign_id,
                "created_at": _now(),
                "dev_campaign": is_dev_campaign(campaign_id, cfg),
                "git_sha_at_creation": git["git_sha"],  # information only (see campaign_fingerprint)
                "git_dirty_at_creation": git["git_dirty"],  # information only (dev campaigns may be dirty)
                "fingerprint": fingerprint,
                "fingerprint_sha256": canonical_sha256(fingerprint),
            },
        )
    return canonical_sha256(fingerprint)


@functools.cache
def environment_snapshot() -> dict[str, Any]:
    """core.env_info.env_info() computed in a short-lived child process.

    Why not in this process: env_info imports torch and queries the CUDA device; in the long-lived campaign
    process that could create a CUDA context holding GPU memory for the whole night. The child exits at once.
    """
    code = "import json; from cilia_agent.core.env_info import env_info; print(json.dumps(env_info()))"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            cwd=ROOT,
            check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as e:
        return {"error": f"env_info failed: {type(e).__name__}"}


def _check_fingerprint(out_dir: Path, fingerprint: dict[str, Any]) -> None:
    manifest = out_dir / "manifest.json"
    if not manifest.exists():
        return  # nothing to compare with
    old = read_json(manifest).get("fingerprint", {})
    diff = sorted(k for k in set(old) | set(fingerprint) if old.get(k) != fingerprint.get(k))
    if diff:
        raise CampaignMismatch(
            f"{_where(out_dir)} was run with different settings ({', '.join(diff)}); use another "
            "--campaign-id (or bump campaign_id in configs/campaign.yaml) instead of mixing settings"
        )


def _where(out_dir: Path) -> str:
    return f"{out_dir.parents[1].name}/{out_dir.parent.name}/{out_dir.name}"  # cid/method/rK, no abs path


def run_state(out_dir: Path) -> Literal["new", "done", "partial"]:
    if (out_dir / "search_result.json").exists():
        return "done"
    if out_dir.exists() and any(out_dir.iterdir()):
        return "partial"
    return "new"


def move_aside(out_dir: Path) -> Path:
    """campaigns/<cid>/_aborted/<timestamp>_<method>_r<k>: outside the */r*/ pattern read by eval."""
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")  # no ':' (not allowed in Windows names)
    aside = out_dir.parents[1] / "_aborted" / f"{stamp}_{out_dir.parent.name}_{out_dir.name}"
    aside.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out_dir), str(aside))
    return aside


def _prepare(
    out_dir: Path, fingerprint: dict[str, Any], *, restart_run: bool, log: Log
) -> SearchResult | None:
    """The existing result of a finished run (skip), or None after making sure the directory is fresh."""
    state = run_state(out_dir)
    if state == "done":
        _check_fingerprint(out_dir, fingerprint)
        log(f"skip {_where(out_dir)}: already finished")
        return SearchResult.model_validate(read_json(out_dir / "search_result.json"))
    if state == "partial":
        if not restart_run:
            raise RunIncomplete(
                f"{_where(out_dir)} is half-finished (no search_result.json); rerun with --restart-run to move "
                "it aside and start that run again"
            )
        log(f"moved half-finished {_where(out_dir)} aside to _aborted/{move_aside(out_dir).name}")
    return None


def _manifest(
    *,
    cfg: CampaignConfig,
    trainer: Trainer,
    kind: str,
    campaign_id: str,
    method: str,
    repeat: int,
    campaign_fingerprint_sha256: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "method": method,
        "repeat": repeat,
        "kind": kind,
        "status": "running",
        "started_at": _now(),
        "trainer_kind": trainer.kind,
        "device": getattr(_inner(trainer), "device", None),
        "dataset_id": cfg.dataset_id,
        "hard_kill_margin_seconds": cfg.hard_kill_margin_seconds,
        "config_sha256": config_hashes(),
        "data": data_summary(trainer),  # content sha256 + image/label counts per split, never a path
        "campaign_fingerprint_sha256": campaign_fingerprint_sha256,
        "code_sha256": code_fingerprint(),
        **extra,
        "git": git_state(ROOT),
        "env": environment_snapshot(),
    }


def _summary(result: SearchResult, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "n_trials": result.n_trials,
        "selected_trial_id": result.selected_trial_id,
        "selected_val_mask_map50_95": result.selected_val_mask_map50_95,
        "gpu_seconds_used": result.gpu_seconds_used,
        "wall_seconds": result.wall_seconds,
        "stop_reason": result.stop_reason,
        **(extra or {}),
    }


def _finish_manifest(
    out_dir: Path, manifest: dict[str, Any], result: SearchResult, extra: dict[str, Any] | None = None
) -> None:
    manifest.update(status="complete", finished_at=_now(), summary=_summary(result, extra))
    write_json(out_dir / "manifest.json", manifest)


def batch_reductions(out_dir: Path) -> list[dict[str, Any]]:
    """Trials that trained with a smaller batch than requested (Ultralytics halves the batch after an OOM in
    the first epoch): ``[{"trial_id", "requested", "effective"}]``. The effective batch comes from the trial's
    applied_args, or else from the worker's result.json."""
    found = []
    for rec in read_jsonl(out_dir / "trials.jsonl"):
        args = (rec.get("result") or {}).get("applied_args") or {}
        requested, effective = args.get("batch"), args.get("effective_batch")
        info = out_dir / "trials" / str(rec.get("trial_id")) / "result.json"
        if effective is None and info.is_file():
            with contextlib.suppress(OSError, ValueError, AttributeError):
                effective = (read_json(info).get("info") or {}).get("effective_batch")
        ints = all(isinstance(v, int) and not isinstance(v, bool) for v in (requested, effective))
        if ints and 0 < effective < requested:  # batch <= 0 / a float = Ultralytics auto-batch: not checked
            found.append({"trial_id": rec.get("trial_id"), "requested": requested, "effective": effective})
    return found


def _batch_check(out_dir: Path, log: Log) -> dict[str, Any]:
    reduced = batch_reductions(out_dir)
    if reduced:
        shown = ", ".join(f"{r['trial_id']}: {r['effective']} < {r['requested']}" for r in reduced[:5])
        log(
            f"WARN {_where(out_dir)}: Ultralytics trained {len(reduced)} trial(s) with a smaller batch than "
            f"requested ({shown}), so they are not comparable with the others; set a smaller batch in "
            "configs/fixed_train_args.yaml (and rerun the pilot) before the campaign"
        )
    return {"n_batch_reduced": len(reduced), "batch_reduced": reduced}


# ------------------------------------------------------------------------------------------- runs
def run_dir(campaigns_dir: Path, campaign_id: str, method: str, repeat: int) -> Path:
    return Path(campaigns_dir) / campaign_id / method / f"r{repeat}"


def search_fingerprint(
    cfg: CampaignConfig, space: SearchSpace, trainer: Trainer, method: str, client: Any = None
) -> dict[str, Any]:
    """What must be identical between a run and its resumed/skipped self (the campaign-level settings are
    checked by ``check_campaign``; this adds the per-method parts: LLM client type, TPE settings)."""
    hashes = config_hashes()
    llm = None
    if method in LLM_METHODS:  # client type, LLM settings and the agent's cost model (pilot file)
        pilot = sha256_file(PILOT_COSTS)[:8] if PILOT_COSTS.exists() else "defaults"
        llm = f"{type(client).__name__}:{_short_hash(cfg.llm.model_dump())}:{pilot}"
    return {
        **_id_settings(cfg.model_copy(update={"trainer": trainer.kind}), space),
        "device": getattr(_inner(trainer), "device", None),  # the device actually used
        "dataset_id": cfg.dataset_id,
        "seed_base": cfg.seed_base,
        "hard_kill_margin": cfg.hard_kill_margin_seconds,
        "fixed_train_args": hashes.get("fixed_train_args.yaml"),
        "augmentation_profiles": hashes.get("augmentation_profiles.yaml"),
        "data": data_fingerprint(trainer),
        "llm": llm,
        "tpe": _short_hash(cfg.tpe.model_dump()) if method == "tpe" else None,
    }


def _default_log(msg: str) -> None:
    print(msg, flush=True)  # flushed: an overnight run's output must reach a redirected log at once


def searcher_stats(searcher: Any) -> dict[str, Any]:
    """Diagnostics a searcher keeps in memory only (None where the method has no such counter)."""
    return {
        "n_reflection_failures": getattr(searcher, "n_reflection_failures", None),
        "tpe_n_duplicates": getattr(searcher, "n_duplicates", None),
        "tpe_n_fallbacks": getattr(searcher, "n_fallbacks", None),
    }


def run_one(
    method: str,
    repeat: int,
    *,
    cfg: CampaignConfig,
    space: SearchSpace,
    trainer: Trainer,
    campaign_id: str,
    client: Any = None,
    campaigns_dir: Path = CAMPAIGNS_DIR,
    restart_run: bool = False,
    block_position: int | None = None,
    on_trial: Callable[[TrialRecord], None] | None = None,
    log: Log = _default_log,
) -> SearchResult:
    """One search (method x repeat) through core.runner.run_search, with manifest and LLM transcript."""
    out_dir = run_dir(campaigns_dir, campaign_id, method, repeat)
    if method in LLM_METHODS and client is None:
        client = build_client(cfg)  # no network call yet
    campaign_sha = check_campaign(
        cfg, space, trainer, campaign_id, campaigns_dir, starting=run_state(out_dir) != "done"
    )
    fingerprint = search_fingerprint(cfg, space, trainer, method, client)
    existing = _prepare(out_dir, fingerprint, restart_run=restart_run, log=log)
    if existing is not None:
        return existing

    llm_info = None
    if method in LLM_METHODS:
        try:  # raises if the server is down, the model is missing or its digest differs from the pinned one
            verified = client.verify_model()
        except LLMError as e:
            raise CampaignError(f"LLM check before {_where(out_dir)} failed: {e}") from e
        llm_info = {**verified, "settings": cfg.llm.model_dump(), "client": type(client).__name__}
    searcher = build_searcher(method, space, repeat, cfg, client)
    manifest = _manifest(
        cfg=cfg,
        trainer=trainer,
        kind="search",
        campaign_id=campaign_id,
        method=method,
        repeat=repeat,
        campaign_fingerprint_sha256=campaign_sha,
        block_position=block_position,
        sampler_seed=sampler_seed(cfg.seed_base, repeat),
        seed_base=cfg.seed_base,
        budget_gpu_seconds=cfg.budget_gpu_seconds,
        min_trial_seconds=cfg.min_trial_seconds,
        space_version=space.version(),
        space_size=space.size,
        space_dimensions={k: list(v) for k, v in space.dimensions.items()},
        cost_model_source=getattr(getattr(searcher, "cost_model", None), "source", None),
        pilot_costs_sha256=sha256_file(PILOT_COSTS)
        if method in LLM_METHODS and PILOT_COSTS.exists()
        else None,
        llm=llm_info,
        fingerprint=fingerprint,
    )
    write_json(out_dir / "manifest.json", manifest)
    (out_dir / "events.jsonl").touch()  # the runner appends only when something happens; empty = no events
    ledger = BudgetLedger(cfg.budget_gpu_seconds, min_trial_seconds=cfg.min_trial_seconds)
    try:
        result = run_search(
            searcher,
            guard_trainer(trainer, cfg, client, out_dir),
            space,
            ledger,
            campaign_id=campaign_id,
            method=method,
            repeat=repeat,
            seed_base=cfg.seed_base,
            out_dir=out_dir,
            on_trial=on_trial,
        )
    finally:  # also after a crash: the transcript explains what the agent did up to that point
        if isinstance(searcher, LLMSearcher):
            searcher.dump_transcript(out_dir / "llm_transcript.jsonl")
    extra = {**searcher_stats(searcher), **_batch_check(out_dir, log)}
    failures = server_failures(out_dir, getattr(searcher, "transcript", ()))
    if failures:
        # the Ollama server failed, not the agent (a decision lost, or a lesson missing from the reflection
        # variant): keep the run out of the results and make it "partial", to be redone from scratch
        (out_dir / "search_result.json").replace(out_dir / "search_result.server_failure.json")
        write_json(
            out_dir / "manifest.json",
            {
                **manifest,
                "status": "llm_server_failure",
                "finished_at": _now(),
                "summary": _summary(result, {**extra, "server_failures": len(failures)}),
            },
        )
        raise CampaignError(
            f"{_where(out_dir)}: the Ollama server failed {len(failures)} time(s) ({failures[-1][:120]}); "
            "fix it (scripts/check_env.py), then rerun with --restart-run"
        )
    _finish_manifest(out_dir, manifest, result, extra)
    return result


# LLMError texts of llm_client that mean "server unavailable" (an agent failure would be a bad reply instead)
SERVER_FAILURE_MARKERS = ("cannot reach Ollama", "did not answer within", "returned HTTP 5")


def server_failures(out_dir: Path, transcript: Sequence[dict[str, Any]] = ()) -> list[str]:
    """Server-side LLM failures of a search: decisions lost to them (events.jsonl, proposal_failed) and
    reflection calls lost to them (transcript entries kind="reflection" with an error). Any of them means the
    run is an infrastructure failure, not an agent result (PROTOCOL Section 7, rule 10)."""
    reasons = [
        str(e.get("reason", ""))
        for e in read_jsonl(out_dir / "events.jsonl")
        if e.get("event") == "proposal_failed"
    ]
    reasons += [
        f"reflection: {e.get('error')}"
        for e in transcript
        if e.get("kind") == "reflection" and e.get("error")
    ]
    return [r for r in reasons if any(m in r for m in SERVER_FAILURE_MARKERS)]


def run_reference(
    ref: Reference,
    seed_index: int,
    *,
    cfg: CampaignConfig,
    trainer: Trainer,
    campaign_id: str,
    space: SearchSpace | None = None,
    cap_seconds: float = DEFAULT_REFERENCE_CAP_SECONDS,
    campaigns_dir: Path = CAMPAIGNS_DIR,
    restart_run: bool = False,
    log: Log = _default_log,
) -> SearchResult:
    """One fixed reference training (no search, not part of any search budget); repeat = seed index.
    ``space`` only enters the campaign fingerprint (default: configs/search_space.yaml)."""
    out_dir = run_dir(campaigns_dir, campaign_id, ref.name, seed_index)
    seed = ref.seeds[seed_index]
    campaign_sha = check_campaign(
        cfg,
        space or SearchSpace.from_yaml(SPACE_FILE),
        trainer,
        campaign_id,
        campaigns_dir,
        starting=run_state(out_dir) != "done",
    )
    hashes = config_hashes()
    fingerprint = {
        "trainer": trainer.kind,
        "device": getattr(_inner(trainer), "device", None),
        "dataset_id": cfg.dataset_id,
        "cap_seconds": cap_seconds,
        "seed": seed,
        "config": ref.config.model_dump(),
        "overrides": ref.overrides,
        "fixed_train_args": hashes.get("fixed_train_args.yaml"),
        "augmentation_profiles": hashes.get("augmentation_profiles.yaml"),
        "data": data_fingerprint(trainer),
    }
    existing = _prepare(out_dir, fingerprint, restart_run=restart_run, log=log)
    if existing is not None:
        return existing
    manifest = _manifest(
        cfg=cfg,
        trainer=trainer,
        kind="reference",
        campaign_id=campaign_id,
        method=ref.name,
        repeat=seed_index,
        campaign_fingerprint_sha256=campaign_sha,
        seed=seed,
        cap_seconds=cap_seconds,
        reference=ref.model_dump(),
        fingerprint=fingerprint,
    )
    write_json(out_dir / "manifest.json", manifest)
    run_fixed(
        guard_trainer(trainer, cfg, None, out_dir),
        ref.config,
        campaign_id=campaign_id,
        method=ref.name,
        repeat=seed_index,
        seed=seed,
        out_dir=out_dir,
        cap_seconds=cap_seconds,
        overrides=ref.overrides,
    )
    result = SearchResult.model_validate(read_json(out_dir / "search_result.json"))
    _finish_manifest(out_dir, manifest, result, _batch_check(out_dir, log))
    return result


def block_plan(methods: Sequence[str], repeats: int) -> list[tuple[int, int, str]]:
    """(repeat, position, method): the method order is rotated by one per repeat (ABCD, BCDA, CDAB, ...)."""
    plan = []
    for r in range(repeats):
        k = r % len(methods)
        for pos, m in enumerate([*methods[k:], *methods[:k]]):
            plan.append((r, pos, m))
    return plan


def run_campaign(
    cfg: CampaignConfig,
    *,
    space: SearchSpace,
    trainer: Trainer,
    campaign_id: str,
    methods: Sequence[str] | None = None,
    repeats: int | None = None,
    client: Any = None,
    campaigns_dir: Path = CAMPAIGNS_DIR,
    restart_run: bool = False,
    on_trial: Callable[[TrialRecord], None] | None = None,
    log: Log = _default_log,
) -> list[SearchResult]:
    """All repeats x methods. ``methods`` selects a subset but keeps the campaign.yaml order for rotation."""
    if methods is not None:
        unknown = sorted(set(methods) - set(cfg.methods))
        if unknown:
            raise ValueError(f"methods {unknown} are not in campaign.yaml methods {cfg.methods}")
    chosen = [m for m in cfg.methods if methods is None or m in methods]
    plan = block_plan(chosen, cfg.repeats if repeats is None else repeats)
    states = {(r, m): run_state(run_dir(campaigns_dir, campaign_id, m, r)) for r, _, m in plan}
    # refuse BEFORE spending hours on the other runs: other settings/code, dirty tree, half-finished runs
    check_campaign(
        cfg, space, trainer, campaign_id, campaigns_dir, starting=any(s != "done" for s in states.values())
    )
    partial = [f"{campaign_id}/{m}/r{r}" for (r, m), s in states.items() if s == "partial"]
    if partial and not restart_run:
        raise RunIncomplete(
            f"half-finished runs: {', '.join(partial)}; rerun with --restart-run to move them aside and redo them"
        )
    if client is None and any(m in LLM_METHODS for m in chosen):
        client = build_client(cfg)
    results = []
    for i, (repeat, pos, method) in enumerate(plan, 1):
        log(f"[{i}/{len(plan)}] {campaign_id}/{method}/r{repeat}")
        results.append(
            run_one(
                method,
                repeat,
                cfg=cfg,
                space=space,
                trainer=trainer,
                campaign_id=campaign_id,
                client=client,
                campaigns_dir=campaigns_dir,
                restart_run=restart_run,
                block_position=pos,
                on_trial=on_trial,
                log=log,
            )
        )
    return results


# ------------------------------------------------------------------------------------------- console output
def trial_line(record: TrialRecord) -> str:
    """One progress line per trial: numbers and enums only (no paths, no error text)."""
    r = record.result
    score = "-" if r.val_mask_map50_95 is None else f"{r.val_mask_map50_95:.4f}"
    llm = f"  llm {record.llm.calls} calls {record.llm.wall_seconds:.0f}s" if record.llm.calls else ""
    return (
        f"  {record.method} r{record.repeat} t{record.trial_index:02d} {record.config.short():<30} "
        f"{r.status.value:<12} {r.epochs_completed}/{record.config.epochs} ep  val {score}  "
        f"gpu {record.budget.charged_gpu_seconds:.0f}s  left {record.budget.remaining_after:.0f}s{llm}"
    )


def result_line(result: SearchResult) -> str:
    val = "-" if result.selected_val_mask_map50_95 is None else f"{result.selected_val_mask_map50_95:.4f}"
    return (
        f"{result.method:<18} r{result.repeat}  trials {result.n_trials:>2} (failed {result.n_failed}, "
        f"rejected {result.n_rejected})  gpu {result.gpu_seconds_used:.0f}s  selected {result.selected_trial_id} "
        f"val {val}  stop {result.stop_reason}"
    )
