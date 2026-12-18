"""Real trainer: one Ultralytics YOLOv8-seg training per trial, run in a killable subprocess.

Budget rule (identical for every method): ``gpu_seconds`` is the wall time the PARENT measures from spawning the
worker to its exit, so Python/torch start-up, dataset checks, training, the final re-validation of best.pt and
process teardown are all charged. The worker soft-stops itself at an epoch boundary before the grant runs out
(see ``_train_worker.should_soft_stop``); if it is still alive at grant + ``hard_kill_margin_seconds`` the whole
process tree is killed and the trial is a TIMEOUT without a score. The parent waits in 1 s slices, so Ctrl+C
reaches it promptly on every OS (a single long ``wait`` blocks signal handling on Windows) and kills the tree.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ..core.store import read_json, write_json
from ..core.types import EpochPoint, TrainResult, TrialConfig, TrialStatus
from ._train_worker import CURVE_FILE, RESULT_FILE, SPEC_FILE, WorkerSpec
from .ultra_env import INTEGRATIONS, default_cache_dir, ultralytics_settings  # noqa: F401 (re-exported)

# Derived from the TrialConfig or owned by the trainer. 'time' is forbidden because Ultralytics re-plans epochs and
# the LR schedule from it after every epoch (engine/trainer.py); 'split' is pinned to "val" so training-time
# validation can never read another split.
PROTECTED_KEYS = frozenset(
    {
        "model",
        "data",
        "imgsz",
        "epochs",
        "lr0",
        "seed",
        "close_mosaic",
        "device",
        "project",
        "name",
        "exist_ok",
    }
    | {"split", "time", "resume"}
)
PATH_KEYS = ("model", "data", "project")  # stored by base name only in applied_args
# May be set in fixed_train_args.yaml only (never by an augmentation profile or a reference's overrides): the
# re-validation of best.pt and the test evaluation use the fixed values, so every trial of every method, the
# references included, must train and validate with exactly these.
FIXED_ONLY_KEYS = frozenset({"overlap_mask", "max_det", "cache"})
ULTRALYTICS_DEFAULT_WARMUP_BIAS_LR = 0.1  # cfg/default.yaml; only optimizer=auto resets it to 0.0
WAIT_SLICE_SECONDS = 1.0


def load_fixed_args(path: str | Path) -> dict[str, Any]:
    """configs/fixed_train_args.yaml as a dict. ``batch`` and ``max_det`` must be positive integers: the
    re-validation in the worker and the one-shot test evaluation both read them from here."""
    args = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(args, dict):
        raise ValueError("fixed train args must be a mapping")
    for key in ("batch", "max_det"):
        value = args.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"fixed train args must set {key} to a positive integer (validation and test use it)"
            )
    return args


def check_warmup_bias_lr(kwargs: Mapping[str, Any]) -> None:
    """An explicit optimizer keeps Ultralytics' warmup_bias_lr default of 0.1, which destroys the pretrained mask
    head (only optimizer=auto resets it to 0). Refuse that combination."""
    optimizer = kwargs.get("optimizer", "auto")
    warmup = kwargs.get("warmup_bias_lr", ULTRALYTICS_DEFAULT_WARMUP_BIAS_LR)
    if optimizer != "auto" and float(warmup) != 0.0:
        raise ValueError(
            f"optimizer={optimizer!r} needs warmup_bias_lr: 0.0 (got {warmup}); Ultralytics resets it only for "
            "optimizer=auto, and the default 0.1 destroys the pretrained mask head"
        )


def close_mosaic_epochs(epochs: int) -> int:
    """Mosaic is switched off for the last quarter of the epochs (at least one)."""
    return max(1, epochs // 4)


def build_train_kwargs(
    config: TrialConfig,
    *,
    seed: int,
    data: str,
    device: str,
    weights: Path,
    trial_dir: Path,
    fixed_args: Mapping[str, Any],
    aug_profiles: Mapping[str, Mapping[str, Any]],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """fixed args < augmentation profile < per-trial values < overrides (e.g. ref_defaults: optimizer=auto)."""
    if config.augmentation_profile not in aug_profiles:
        raise ValueError(
            f"unknown augmentation_profile {config.augmentation_profile!r}; known: {sorted(aug_profiles)}"
        )
    profile = aug_profiles[config.augmentation_profile]
    for source, args in (
        ("fixed args", fixed_args),
        ("augmentation profile", profile),
        ("overrides", overrides or {}),
    ):
        bad = sorted(set(args) & PROTECTED_KEYS)
        if bad:
            raise ValueError(f"{source} may not set {bad}: these come from the TrialConfig or the trainer")
        fixed_only = sorted(set(args) & FIXED_ONLY_KEYS) if source != "fixed args" else []
        if fixed_only:
            raise ValueError(
                f"{source} may not set {fixed_only}: they are fixed for every trial and the test"
            )
    kwargs = {
        **fixed_args,
        **profile,
        "model": str(weights),
        "data": data,
        "imgsz": config.imgsz,
        "epochs": config.epochs,
        "lr0": config.lr0,
        "seed": seed,
        "close_mosaic": close_mosaic_epochs(config.epochs),
        "device": device,
        "project": str(trial_dir),  # must be absolute, otherwise Ultralytics nests it under runs_dir
        "name": "train",
        "exist_ok": True,
        "split": "val",
        **(overrides or {}),
    }
    check_warmup_bias_lr(kwargs)
    return kwargs


def public_args(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """applied_args without absolute paths (they could reach results/ or a prompt)."""
    return {k: Path(v).name if k in PATH_KEYS and isinstance(v, str) else v for k, v in kwargs.items()}


def new_process_group_kwargs() -> dict[str, Any]:
    """Own process group, so a hard kill reaches the dataloader workers and Ctrl+C is handled by the parent."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}  # setsid(): process group id == worker pid


def kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Kill the worker and every child it started. Call before the worker is reaped (its pid is still ours)."""
    with contextlib.suppress(OSError):
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def wait_for_exit(
    proc: subprocess.Popen[Any], deadline: float, *, slice_seconds: float = WAIT_SLICE_SECONDS
) -> bool:
    """Wait until the worker exits (True) or ``time.monotonic()`` passes ``deadline`` (False, still running).

    Short slices: on Windows ``Popen.wait(timeout)`` is one ``WaitForSingleObject`` call during which Python runs
    no signal handler, so a single long wait would delay Ctrl+C until the hard-kill deadline.
    """
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return proc.poll() is not None
        try:
            proc.wait(timeout=min(slice_seconds, remaining))
            return True
        except subprocess.TimeoutExpired:
            continue


def read_curve(path: Path) -> list[EpochPoint]:
    """Tolerant: a hard kill can leave a half-written last line."""
    if not path.exists():
        return []
    points = []
    for line in path.read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(ValidationError, ValueError):
            points.append(EpochPoint.model_validate_json(line))
    return points


def read_worker_result(path: Path) -> TrainResult | None:
    """The worker's TrainResult, or None if result.json is missing or invalid."""
    try:
        return TrainResult.model_validate(read_json(path)["result"])
    except (OSError, ValueError, KeyError, TypeError):  # ValidationError is a ValueError
        return None


def read_worker_info(path: Path) -> dict[str, Any]:
    """The worker's ``info`` block of result.json ({} if missing or invalid)."""
    try:
        info = read_json(path).get("info")
    except (OSError, ValueError, AttributeError):
        return {}
    return info if isinstance(info, dict) else {}


def effective_args(info: Mapping[str, Any]) -> dict[str, Any]:
    """What Ultralytics really used, for ``applied_args``: the batch after a first-epoch OOM halving (the trial is
    kept; the campaign layer flags effective_batch < batch) and AMP (always False on cpu/mps)."""
    out: dict[str, Any] = {}
    if isinstance(info.get("effective_batch"), int) and not isinstance(info["effective_batch"], bool):
        out["effective_batch"] = info["effective_batch"]
    if isinstance(info.get("amp"), bool):
        out["effective_amp"] = info["amp"]
    return out


class UltralyticsTrainer:
    kind = "ultralytics"

    def __init__(
        self,
        data_yaml: str | Path,
        *,
        device: str,
        fixed_args_path: str | Path,
        aug_profiles_path: str | Path,
        hard_kill_margin_seconds: float = 60,
        weights_cache_dir: str | Path | None = None,
    ):
        data = Path(data_yaml).expanduser()
        if data.is_file():
            if (yaml.safe_load(data.read_text(encoding="utf-8")) or {}).get("test"):
                raise ValueError(
                    "the training data yaml must not have a 'test' split (test is evaluated once, later)"
                )
            self.data = str(data.resolve())  # the worker runs with cwd = trial_dir
        else:
            self.data = str(data_yaml)  # an Ultralytics built-in such as "coco8-seg.yaml"
        self.device = str(device)  # explicit: "0" (CUDA), "mps" or "cpu"
        self.fixed_args: dict[str, Any] = load_fixed_args(fixed_args_path)
        check_warmup_bias_lr(self.fixed_args)  # fail at start-up, not at the first trial
        self.aug_profiles: dict[str, dict[str, Any]] = yaml.safe_load(
            Path(aug_profiles_path).read_text(encoding="utf-8")
        )
        self.hard_kill_margin_seconds = float(hard_kill_margin_seconds)
        self.cache_dir = default_cache_dir()
        self.weights_dir = (
            Path(weights_cache_dir).expanduser().resolve()
            if weights_cache_dir
            else self.cache_dir / "weights"
        )

    def train_kwargs(
        self, config: TrialConfig, seed: int, trial_dir: Path, overrides: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        return build_train_kwargs(
            config,
            seed=seed,
            data=self.data,
            device=self.device,
            weights=self.weights_dir / f"{config.model}.pt",
            trial_dir=trial_dir,
            fixed_args=self.fixed_args,
            aug_profiles=self.aug_profiles,
            overrides=overrides,
        )

    def validation_kwargs(self, config: TrialConfig, trial_dir: Path) -> dict[str, Any]:
        """``validate_weights`` arguments (except the weights) for the re-validation of best.pt. batch and max_det
        come from the fixed args, exactly as in the test evaluation (never from a reference's overrides)."""
        return {
            "data_yaml": self.data,
            "split": "val",
            "imgsz": config.imgsz,
            "device": self.device,
            "batch": int(self.fixed_args["batch"]),
            "max_det": int(self.fixed_args["max_det"]),
            "save_dir": str(trial_dir),
        }

    def worker_command(self, spec_path: Path) -> list[str]:
        """Same interpreter as the parent (the venv). Separate method so tests can run a fake worker."""
        return [sys.executable, "-m", "cilia_agent.trainers._train_worker", str(spec_path)]

    def worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2])  # .../src: the worker imports this very code
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"  # live worker.log
        # Windows: Ultralytics re-encodes only stdout; redirected stderr (tqdm, tracebacks) needs this
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("ULTRALYTICS_API_KEY", None)
        return env

    def run_trial(
        self,
        config: TrialConfig,
        max_gpu_seconds: float,
        seed: int,
        *,
        trial_dir: Path,
        overrides: dict[str, Any] | None = None,
    ) -> TrainResult:
        trial_dir = Path(trial_dir).resolve()
        trial_dir.mkdir(parents=True, exist_ok=True)
        for name in (RESULT_FILE, CURVE_FILE):  # leftovers of an interrupted earlier attempt must not be read
            (trial_dir / name).unlink(missing_ok=True)
        kwargs = self.train_kwargs(config, seed, trial_dir, overrides)
        applied = public_args(kwargs)
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        deadline = max_gpu_seconds + self.hard_kill_margin_seconds
        cmd = self.worker_command(trial_dir / SPEC_FILE)

        timed_out = False
        with (trial_dir / "worker.log").open("wb") as log:
            spawn_time, t0 = time.time(), time.monotonic()
            spec = WorkerSpec(
                trial_dir=str(trial_dir),
                train_kwargs=kwargs,
                validation=self.validation_kwargs(config, trial_dir),
                max_gpu_seconds=max_gpu_seconds,
                spawn_time=spawn_time,
                cache_dir=str(self.cache_dir),
                weights_dir=str(self.weights_dir),
            )
            write_json(trial_dir / SPEC_FILE, spec)
            proc = subprocess.Popen(  # cwd = trial_dir: stray relative writes cannot land in the repo
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=trial_dir,
                env=self.worker_env(),
                **new_process_group_kwargs(),
            )
            try:
                if not wait_for_exit(proc, t0 + deadline):
                    timed_out = True
                    kill_process_tree(proc)
            except BaseException:  # e.g. Ctrl+C in the parent: never leave an orphan holding the GPU
                kill_process_tree(proc)
                raise
            gpu_seconds = round(time.monotonic() - t0, 3)
        write_json(
            trial_dir / "trainer_run.json",
            {
                "returncode": proc.returncode,
                "timed_out": timed_out,
                "deadline_seconds": deadline,
                "gpu_seconds": gpu_seconds,
            },
        )

        curve = read_curve(trial_dir / CURVE_FILE)
        fallback = {
            "gpu_seconds": gpu_seconds,
            "epochs_completed": len(curve),
            "curve": curve,
            "applied_args": applied,
        }
        if timed_out:
            return TrainResult(status=TrialStatus.TIMEOUT, error="timeout", **fallback)
        result = read_worker_result(trial_dir / RESULT_FILE)
        if result is None:  # native crash, killed from outside, invalid file
            return TrainResult(status=TrialStatus.FAILED_ERROR, error="exception:NoResult", **fallback)
        applied.update(effective_args(read_worker_info(trial_dir / RESULT_FILE)))
        return result.model_copy(update={"gpu_seconds": gpu_seconds, "curve": curve, "applied_args": applied})
