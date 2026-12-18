"""Training subprocess: ``python -m cilia_agent.trainers._train_worker <spec.json>``.

Why a subprocess: the parent can measure wall time from spawn to exit (one rule for every method), can hard-kill
a hung run together with its dataloader workers, and every trial starts with fresh GPU memory.

Facts verified in the installed ultralytics 8.4.239 source (engine/trainer.py ``_do_train``):
- ``on_fit_epoch_end`` runs after validation and after ``save_model()`` (best.pt/last.pt are on disk), and the
  loop checks ``if self.stop: break`` right after it, so ``trainer.stop = True`` there ends training after the
  current epoch and then ``final_eval()`` runs.
- ``final_eval()`` strips the optimizer from last.pt and best.pt and then validates best.pt with the TRAINING
  validator (its ``quantize`` is 16 after an AMP training on CUDA, batch 2 x batch). That pass would not match the
  one-shot test evaluation, so the worker runs Ultralytics' trainer with ``final_eval`` reduced to the two
  ``strip_optimizer`` calls (``trainer_without_final_validation``) and re-validates best.pt itself with
  ``validate.validate_weights`` on the val split: the same function and arguments as the test evaluation. Only
  one validation of best.pt is therefore paid, inside the measured time. ``BudgetGuard`` still ignores an
  ``on_fit_epoch_end`` that arrives after the loop (Ultralytics' own ``final_eval`` fires one).
- best.pt is chosen by ``fitness`` = box mAP50-95 + mask mAP50-95 (utils/metrics.py), so the selection metric
  (mask mAP50-95) is taken from the re-validated best.pt, not from ``best_fitness``.
- ``trainer.batch_size`` is halved by Ultralytics after a first-epoch OOM (up to 3 times) and ``trainer.amp`` is
  False on cpu/mps (``check_amp``); both effective values are reported in ``info``.

The module must stay importable without torch (fast unit tests) and keeps the ``__main__`` guard: on Windows the
DataLoader workers are spawned processes that re-import this module.
"""

from __future__ import annotations

import hashlib
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..core.store import append_jsonl, write_json
from ..core.types import SCORED, EpochPoint, TrainResult, TrialStatus
from .metrics import epoch_metrics, final_scores, loss_value
from .ultra_env import isolate_ultralytics
from .validate import validate_weights

SPEC_FILE = "spec.json"
RESULT_FILE = "result.json"
CURVE_FILE = "curve.jsonl"

# Soft-stop reserve: after the last epoch come final_eval (strip_optimizer on last.pt/best.pt), the re-validation of
# best.pt by validate_weights (model load + fuse + dataset check + one validation pass over the val split) and
# process exit. The validation pass is the same work as one in-training validation (same images, no slow overlap
# branch since overlap_mask=False), so we scale the slowest measured per-epoch "validation + checkpoint save" time
# and add a fixed margin for the model reload, the dataloader build and interpreter teardown. The measured
# re-validation and post-training times are written to result.json ``info`` (revalidation_seconds,
# post_train_seconds next to last_reserve_seconds) so the pilot can check the margin on the real data.
# Measured on the M4 Pro (MPS, 2026-12-18, overlap_mask=False, max_det=1000), yolov8n-seg:
#   BBBC038v1 512 px (133 val images): validation+save 3.1-3.6 s/epoch, re-validation 2.5 s, post-training 2.8 s,
#   reserve 15.4 s;  coco8-seg 320 px: 0.6 s/epoch, re-validation 0.3 s, post-training 0.5 s, reserve 10.9 s.
RESERVE_FACTOR = 1.5
RESERVE_MARGIN_SECONDS = 10.0

OOM_MARKERS = ("out of memory", "cublas_status_alloc_failed")


class WorkerSpec(BaseModel):
    """Everything the worker needs, written by the parent as spec.json."""

    model_config = ConfigDict(extra="forbid")

    trial_dir: str
    train_kwargs: dict[str, Any]  # passed unchanged to YOLO.train; 'model' is the absolute weights path
    # validate_weights kwargs except the weights: split="val", batch and max_det from the fixed args
    validation: dict[str, Any]
    max_gpu_seconds: float
    spawn_time: float  # parent's time.time() just before spawning, so the worker can see the same clock
    cache_dir: str  # isolate_ultralytics(cache_dir): private settings, analytics off, dirs outside the repo
    weights_dir: str  # where pretrained weights are cached (Ultralytics settings weights_dir)


class NoValidScore(RuntimeError):
    """Training ended without a re-validated best.pt (reported as exception:NoValidScore)."""


def classify_exception(exc: BaseException) -> tuple[TrialStatus, str]:
    """OOM vs other failures. Only the type name is reported: messages can contain file paths."""
    names = {cls.__name__ for cls in type(exc).__mro__}  # torch.cuda.OutOfMemoryError without importing torch
    text = str(exc).lower()
    if "OutOfMemoryError" in names or (isinstance(exc, RuntimeError) and any(m in text for m in OOM_MARKERS)):
        return TrialStatus.FAILED_OOM, "oom"  # CUDA: "CUDA out of memory", MPS: "MPS backend out of memory"
    return TrialStatus.FAILED_ERROR, f"exception:{type(exc).__name__}"


def final_status(epochs_completed: int, epochs_requested: int) -> TrialStatus | None:
    """COMPLETED if every requested epoch ran, TRUNCATED if soft-stopped after >= 1 epoch, else no score."""
    if epochs_completed >= epochs_requested:
        return TrialStatus.COMPLETED
    if epochs_completed >= 1:
        return TrialStatus.TRUNCATED
    return None


def revalidation_reserve(val_seconds: Sequence[float]) -> float:
    """Seconds to keep free at the end for final_eval + exit (see RESERVE_* above)."""
    return RESERVE_FACTOR * max(val_seconds, default=0.0) + RESERVE_MARGIN_SECONDS


def should_soft_stop(
    elapsed: float, mean_epoch_seconds: float, reserve_seconds: float, max_gpu_seconds: float
) -> bool:
    """Stop now if one more (average) epoch plus the final re-validation would not fit into the grant."""
    return elapsed + mean_epoch_seconds + reserve_seconds > max_gpu_seconds


class BudgetGuard:
    """Ultralytics callbacks: write one EpochPoint per epoch and soft-stop before the GPU-time grant runs out.

    All times are seconds since the parent spawned this process, i.e. the same clock the budget is charged on.
    """

    def __init__(self, *, spawn_time: float, max_gpu_seconds: float, curve_path: Path):
        self.spawn_time = spawn_time
        self.max_gpu_seconds = max_gpu_seconds
        self.curve_path = curve_path
        self.trainer: Any = None  # the Ultralytics trainer, kept for the effective batch / AMP facts
        self.train_start = 0.0  # end of setup (dataset scan, model build, AMP check, dataloaders)
        self.val_start = 0.0
        self.last_epoch_end = 0.0
        self.val_seconds: list[float] = []  # per epoch: validation + checkpoint save
        self.reserve = 0.0
        self.epochs_done = 0
        self.soft_stopped = False
        self.loop_done = False  # True once the training loop will break; later events are not epochs
        self.final_eval_seen = False  # an on_fit_epoch_end after the loop (only Ultralytics' own final_eval)
        self.revalidation_seconds: float | None = None

    def elapsed(self) -> float:
        return time.time() - self.spawn_time

    def on_train_start(self, trainer: Any) -> None:
        self.trainer = trainer
        self.train_start = self.elapsed()

    def on_train_epoch_end(self, trainer: Any) -> None:  # fires right before the epoch's validation
        self.val_start = self.elapsed()

    def on_fit_epoch_end(self, trainer: Any) -> None:
        if self.loop_done:  # an extra call after the loop (Ultralytics' final_eval): not an epoch
            self.final_eval_seen = True
            return
        now = self.elapsed()
        self.epochs_done += 1
        self.last_epoch_end = now
        self.val_seconds.append(now - self.val_start)
        point = EpochPoint(
            epoch=int(trainer.epoch) + 1,
            seconds=round(now, 3),
            train_seg_loss=loss_value(trainer.tloss),
            **epoch_metrics(trainer.metrics),
        )
        append_jsonl(self.curve_path, point)
        mean_epoch = (now - self.train_start) / self.epochs_done
        self.reserve = revalidation_reserve(self.val_seconds)
        if not trainer.stop and should_soft_stop(now, mean_epoch, self.reserve, self.max_gpu_seconds):
            trainer.stop = True  # verified: the loop breaks right after this callback, then final_eval()
            self.soft_stopped = True
        self.loop_done = bool(trainer.stop)  # Ultralytics sets stop itself on the final epoch

    def trainer_facts(self) -> dict[str, Any]:
        """Effective batch / AMP / device of the Ultralytics trainer (empty before training started)."""
        tr = self.trainer
        if tr is None:
            return {}
        facts: dict[str, Any] = {}
        for key, attr, cast in (
            ("effective_batch", "batch_size", int),
            ("amp", "amp", bool),
            ("device", "device", str),
        ):
            value = getattr(tr, attr, None)
            if value is not None:
                try:
                    facts[key] = cast(value)  # amp is a 0-d tensor
                except (TypeError, ValueError, RuntimeError):
                    pass
        return facts

    def timing(self) -> dict[str, Any]:
        reval = self.revalidation_seconds
        # post-training = from the end of the last epoch: final_eval (strip_optimizer) + re-validation + bookkeeping
        post = self.elapsed() - self.last_epoch_end if self.epochs_done else None
        return {
            "setup_seconds": round(self.train_start, 3),
            "val_seconds": [round(s, 3) for s in self.val_seconds],
            "last_reserve_seconds": round(self.reserve, 3),
            "revalidation_seconds": None if reval is None else round(reval, 3),
            "post_train_seconds": None if post is None else round(post, 3),
        }


def trainer_without_final_validation(model: Any) -> type:
    """The task's Ultralytics trainer class with ``final_eval`` reduced to its checkpoint stripping.

    Ultralytics 8.4.239 ``BaseTrainer.final_eval`` = ``strip_optimizer(last)``, ``strip_optimizer(best, updates=
    {"train_results": ...})``, then a validation of best.pt with the training validator. The first two steps are
    copied verbatim (single process: no DDP rank handling needed); the validation is replaced by the worker's own
    ``validate_weights`` call (see the module docstring).
    """
    from ultralytics.utils.torch_utils import strip_optimizer

    base = model.task_map[model.task]["trainer"]

    def final_eval(self: Any) -> None:
        ckpt = strip_optimizer(self.last) if self.last.exists() else {}
        if self.best.exists():
            strip_optimizer(self.best, updates={"train_results": ckpt.get("train_results")})

    return type(f"{base.__name__}WithoutFinalValidation", (base,), {"final_eval": final_eval})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train(spec: WorkerSpec, guard: BudgetGuard) -> tuple[TrainResult, dict[str, Any]]:
    # before the first ultralytics import of this process
    isolate_ultralytics(Path(spec.cache_dir), weights_dir=Path(spec.weights_dir))
    from ultralytics import YOLO

    model = YOLO(spec.train_kwargs["model"])  # absolute path -> a missing file is downloaded exactly there
    for event in ("on_train_start", "on_train_epoch_end", "on_fit_epoch_end"):
        model.add_callback(event, getattr(guard, event))
    model.train(trainer=trainer_without_final_validation(model), **spec.train_kwargs)

    best = Path(model.trainer.best)
    epochs_requested = int(spec.train_kwargs["epochs"])
    status = final_status(guard.epochs_done, epochs_requested)
    if status is None or not best.exists():
        raise NoValidScore("no best.pt")
    t0 = guard.elapsed()
    validation = validate_weights(best, **spec.validation)  # the selection score (same call as the test)
    guard.revalidation_seconds = guard.elapsed() - t0
    scores = final_scores(validation)
    if scores["val_mask_map50_95"] is None:
        raise NoValidScore("no re-validated best.pt")
    result = TrainResult(
        status=status,
        gpu_seconds=round(guard.elapsed(), 3),  # the parent replaces this with its own spawn-to-exit time
        epochs_completed=guard.epochs_done,
        weights_path=str(best.resolve()),
        weights_sha256=sha256_file(best),
        **scores,
    )
    info = {
        "soft_stopped": guard.soft_stopped,
        "epochs_requested": epochs_requested,
        **guard.trainer_facts(),  # effective_batch: Ultralytics halves the batch on a first-epoch OOM
        "revalidation": {k: validation.get(k) for k in ("mask_precision", "mask_recall", "n_images")},
        **guard.timing(),
    }
    return result, info


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    spec = WorkerSpec.model_validate_json(Path(args[0]).read_text(encoding="utf-8"))
    trial_dir = Path(spec.trial_dir)
    guard = BudgetGuard(
        spawn_time=spec.spawn_time, max_gpu_seconds=spec.max_gpu_seconds, curve_path=trial_dir / CURVE_FILE
    )
    try:
        result, info = train(spec, guard)
    except Exception as exc:  # KeyboardInterrupt/SystemExit propagate; the parent then reports no result
        traceback.print_exc()  # goes to the local worker.log only (may contain paths)
        status, error = classify_exception(exc)
        result = TrainResult(
            status=status,
            gpu_seconds=round(guard.elapsed(), 3),
            epochs_completed=guard.epochs_done,
            error=error,
        )
        info = {"epochs_requested": int(spec.train_kwargs.get("epochs", 0)), **guard.trainer_facts()}
    write_json(trial_dir / RESULT_FILE, {"result": result.model_dump(mode="json"), "info": info})  # atomic
    return 0 if result.status in SCORED else 1


if __name__ == "__main__":  # required: Windows DataLoader workers re-import this module
    sys.exit(main())
