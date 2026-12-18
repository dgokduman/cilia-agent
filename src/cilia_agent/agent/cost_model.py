"""GPU-time estimate for a configuration, used by the LLM agent's ``check_config`` tool and cost table.

Model: ``cost = overhead + epochs * seconds_per_epoch(model, imgsz)``. Epoch time depends on the network
size and the image size; ``overhead`` covers process start, dataset caching and the final re-validation.

Where the numbers come from:
1. Prior: a pilot file (``results/pilot_costs.json``), measured once on the experiment machine and shared by
   all searches and both LLM variants. Format (``validation_seconds`` is optional)::

       {"overhead_seconds": 20.0,
        "seconds_per_epoch": {"yolov8n-seg@512": 7.0, "yolov8n-seg@640": 10.0, ...},
        "validation_seconds": 5.0}

   Without a pilot file (development machine) rough built-in defaults are used.
2. Online refinement from THIS search's own scored (completed or truncated) trials only: once a
   model@imgsz has been trained, its observed seconds per epoch replace the prior; keys not yet seen are
   scaled by the average observed/prior ratio, so a slower or faster machine is learned from the first
   trial. Seconds per epoch are the mean gap between consecutive epoch ends of the trial's curve (an epoch
   = training + per-epoch validation + checkpoint save, without start-up and final re-validation); only a
   trial with fewer than two curve points falls back to ``(gpu_seconds - overhead) / epochs_completed``.
   Failed and timed-out trials are ignored: their charged time says nothing reliable about epoch time.

Soft-stop reserve (mirrors ``trainers/_train_worker.py``): at every epoch end the worker stops if
``elapsed + mean_epoch + reserve > grant`` with ``reserve = RESERVE_FACTOR (1.5) x slowest per-epoch
validation seconds + RESERVE_MARGIN_SECONDS (10 s)`` (``revalidation_reserve``, imported, not copied). A
full run therefore needs ``(time to the end of the last epoch) + reserve <= grant``. ``fits`` checks
``estimate + reserve <= remaining``; because the estimate also contains the final re-validation and exit,
this is slightly conservative (by those post-training seconds), never optimistic. The validation seconds
are estimated from this search's curves as the tail ``gpu_seconds - seconds of the last epoch end`` of
each scored trial (final re-validation of best.pt + exit, an upper bound of one validation pass), taking
the largest such tail like the worker takes the slowest epoch; before the first scored trial the pilot's
``validation_seconds`` or a small default is used.

Fairness note: Random search and TPE are cost-unaware by design (they are the standard baselines); the cost
model is part of the LLM agent's tools, just as a human would know roughly how long a run takes. All methods
still obey the same budget rules in core.runner.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ..core.types import SCORED, TrialConfig, TrialRecord
from ..trainers._train_worker import revalidation_reserve

# Placeholders so the code runs without a pilot; replaced by results/pilot_costs.json on the GPU machine.
DEFAULT_OVERHEAD_SECONDS = 20.0
DEFAULT_SECONDS_PER_EPOCH: dict[str, float] = {
    "yolov8n-seg@512": 7.0,
    "yolov8n-seg@640": 10.0,
    "yolov8s-seg@512": 11.0,
    "yolov8s-seg@640": 16.0,
}
FALLBACK_SECONDS_PER_EPOCH = 16.0  # unknown key -> assume the slowest default (pessimistic)
# One validation pass before any trial of the search has been measured (MPS, overlap_mask false: ~3 s).
DEFAULT_VALIDATION_SECONDS = 5.0


def cost_key(model: str, imgsz: int) -> str:
    return f"{model}@{imgsz}"


def trial_seconds_per_epoch(record: TrialRecord, overhead_seconds: float) -> float | None:
    """Observed seconds per epoch of one trial, or None if it says nothing about epoch time."""
    res = record.result
    if res.status not in SCORED or res.epochs_completed < 1:
        return None
    ends = [p.seconds for p in res.curve]
    gaps = [b - a for a, b in zip(ends, ends[1:], strict=False) if b - a > 0]
    if gaps:
        return sum(gaps) / len(gaps)
    per_epoch = (res.gpu_seconds - overhead_seconds) / res.epochs_completed
    return per_epoch if per_epoch > 0 else None


def trial_validation_seconds(record: TrialRecord) -> float | None:
    """Seconds after the last epoch end (final re-validation of best.pt + exit) of a scored trial."""
    res = record.result
    if res.status not in SCORED or not res.curve:
        return None
    tail = res.gpu_seconds - res.curve[-1].seconds
    return tail if tail > 0 else None


class CostModel:
    def __init__(
        self,
        overhead_seconds: float,
        seconds_per_epoch: dict[str, float],
        *,
        source: str = "defaults",
        validation_seconds: float = DEFAULT_VALIDATION_SECONDS,
    ):
        self.overhead_seconds = float(overhead_seconds)
        self.seconds_per_epoch = {k: float(v) for k, v in seconds_per_epoch.items()}
        self.source = source  # "pilot" or "defaults"; recorded in the manifest
        self.validation_seconds = float(validation_seconds)  # prior for the soft-stop reserve

    @classmethod
    def from_pilot(cls, path: str | Path | None) -> CostModel:
        """Pilot file if it exists, built-in defaults otherwise (missing keys fall back to the defaults)."""
        if path is None or not Path(path).exists():
            return cls(DEFAULT_OVERHEAD_SECONDS, DEFAULT_SECONDS_PER_EPOCH, source="defaults")
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        spe = {**DEFAULT_SECONDS_PER_EPOCH, **raw.get("seconds_per_epoch", {})}
        return cls(
            float(raw.get("overhead_seconds", DEFAULT_OVERHEAD_SECONDS)),
            spe,
            source="pilot",
            validation_seconds=float(raw.get("validation_seconds", DEFAULT_VALIDATION_SECONDS)),
        )

    def _prior(self, key: str) -> float:
        return self.seconds_per_epoch.get(key, FALLBACK_SECONDS_PER_EPOCH)

    def observed_seconds_per_epoch(self, history: Sequence[TrialRecord]) -> dict[str, float]:
        """Mean observed seconds per epoch for each model@imgsz in this search (one value per trial)."""
        samples: dict[str, list[float]] = {}
        for r in history:
            per_epoch = trial_seconds_per_epoch(r, self.overhead_seconds)
            if per_epoch is not None:
                samples.setdefault(cost_key(r.config.model, r.config.imgsz), []).append(per_epoch)
        return {k: sum(v) / len(v) for k, v in samples.items()}

    def per_epoch(self, model: str, imgsz: int, history: Sequence[TrialRecord]) -> tuple[float, str]:
        """(seconds per epoch, basis); basis is 'this search', 'scaled', or the prior's source."""
        key = cost_key(model, imgsz)
        observed = self.observed_seconds_per_epoch(history)
        if key in observed:
            return observed[key], "this search"
        if observed:
            ratios = [v / self._prior(k) for k, v in observed.items()]
            return self._prior(key) * sum(ratios) / len(ratios), "scaled"
        return self._prior(key), self.source

    def estimate(self, config: TrialConfig, history: Sequence[TrialRecord]) -> float:
        """Estimated GPU seconds for a full (non-truncated) run of ``config``."""
        per_epoch, _ = self.per_epoch(config.model, config.imgsz, history)
        return self.overhead_seconds + config.epochs * per_epoch

    def validation_estimate(self, history: Sequence[TrialRecord]) -> float:
        """Seconds of one validation pass: the largest observed tail of this search, else the prior."""
        tails = [t for r in history if (t := trial_validation_seconds(r)) is not None]
        return max(tails) if tails else self.validation_seconds

    def soft_stop_reserve(self, history: Sequence[TrialRecord]) -> float:
        """The worker's end-of-run reserve, computed with the worker's own rule."""
        return revalidation_reserve([self.validation_estimate(history)])

    def fits(self, estimate: float, reserve: float, remaining: float) -> bool:
        """Would a full run finish all epochs within ``remaining`` (see the module docstring)?"""
        return estimate + reserve <= remaining
