"""The two read-only tools the LLM can call, plus helpers for the LLM-facing view of the history.

Privacy and hygiene rules for everything returned here:
- only numbers, enums and code-written text: never ``weights_path``, ``error`` strings, ``applied_args`` or
  any path (they may contain patient/video identifiers);
- trials are named ``t00, t01, ...`` instead of the runner's ``trial_id`` (``<method>-r<repeat>-tNN``):
  the method name would tell the model which ablation variant it is, and the repeat index is irrelevant.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..core.space import SearchSpace
from ..core.types import BudgetSnapshot, TrialConfig, TrialRecord
from .cost_model import CostModel

MAX_CURVE_POINTS = 30


def llm_trial_id(record: TrialRecord) -> str:
    return f"t{record.trial_index:02d}"


def find_trial(trial_id: str | None, history: Sequence[TrialRecord]) -> TrialRecord | None:
    if not isinstance(trial_id, str):
        return None
    wanted = trial_id.strip().lower()
    return next((r for r in history if llm_trial_id(r) == wanted), None)


def duplicate_of(config: TrialConfig, history: Sequence[TrialRecord]) -> str | None:
    key = config.key()
    return next((llm_trial_id(r) for r in history if r.config.key() == key), None)


def _r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def check_config(
    raw_config: Mapping[str, Any],
    space: SearchSpace,
    history: Sequence[TrialRecord],
    budget: BudgetSnapshot,
    cost_model: CostModel,
) -> dict[str, Any]:
    """Would the runner accept this config, what would it cost, and does it fit? ``valid`` means
    'run_trial would accept it' (in the search space and not a duplicate). ``fits_remaining_budget`` means
    ``estimate + soft-stop reserve <= remaining``: the trainer keeps the reserve free for the final
    re-validation and stops a run early that would eat into it (rule and derivation: agent/cost_model.py)."""
    cfg, errors = space.validate(raw_config)
    dup = duplicate_of(cfg, history) if cfg is not None else None
    if dup is not None:
        errors = [*errors, f"duplicate of {dup}; duplicates are rejected"]
    estimate = round(cost_model.estimate(cfg, history), 1) if cfg is not None else None
    reserve = round(cost_model.soft_stop_reserve(history), 1)
    remaining = round(budget.remaining, 1)
    return {
        "valid": cfg is not None and dup is None,
        "errors": errors,
        "duplicate_of": dup,
        "estimated_gpu_seconds": estimate,
        "soft_stop_reserve_seconds": reserve,
        "remaining_gpu_seconds": remaining,
        "fits_remaining_budget": None if estimate is None else cost_model.fits(estimate, reserve, remaining),
    }


@dataclass(frozen=True)
class CostRow:
    model: str
    imgsz: int
    seconds_per_epoch: float
    basis: str  # "this search", "scaled" (from this search's other keys), "pilot" or "defaults"
    estimates: tuple[tuple[int, float, bool], ...]  # (epochs, estimated GPU s of a full run, fits)


def cost_overview(
    space: SearchSpace, history: Sequence[TrialRecord], budget: BudgetSnapshot, cost_model: CostModel
) -> tuple[float, list[CostRow]]:
    """(soft-stop reserve, one row per model x imgsz of the space) with the same numbers as check_config."""
    reserve = round(cost_model.soft_stop_reserve(history), 1)
    remaining = round(budget.remaining, 1)
    rows = []
    for model in space.dimensions["model"]:
        for imgsz in space.dimensions["imgsz"]:
            per_epoch, basis = cost_model.per_epoch(model, imgsz, history)
            estimates = []
            for epochs in space.dimensions["epochs"]:
                est = round(cost_model.overhead_seconds + epochs * per_epoch, 1)
                estimates.append((int(epochs), est, cost_model.fits(est, reserve, remaining)))
            rows.append(CostRow(model, int(imgsz), round(per_epoch, 1), basis, tuple(estimates)))
    return reserve, rows


def get_trial_curve(trial_id: str, history: Sequence[TrialRecord]) -> dict[str, Any]:
    """Per-epoch validation curve of one finished trial of this search (at most 30 points)."""
    record = find_trial(trial_id, history)
    if record is None:
        raise KeyError(f"unknown trial id {trial_id!r}")  # parse_action rejects unknown ids before this
    curve = record.result.curve
    if len(curve) > MAX_CURVE_POINTS:  # even subsample, always keeping the last epoch
        step = len(curve) / MAX_CURVE_POINTS
        curve = [curve[min(len(curve) - 1, round((i + 1) * step) - 1)] for i in range(MAX_CURVE_POINTS)]
    points = [
        {
            "epoch": p.epoch,
            "seconds": _r(p.seconds),
            "val_mask_map50_95": _r(p.val_mask_map50_95),
            "val_mask_map50": _r(p.val_mask_map50),
            "train_seg_loss": _r(p.train_seg_loss),
            "val_seg_loss": _r(p.val_seg_loss),
        }
        for p in curve
    ]
    return {"trial_id": llm_trial_id(record), "points": points}
