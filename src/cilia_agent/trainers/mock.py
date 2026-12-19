"""Synthetic trainer for development, unit tests and the viva demo.

WARNING: every number produced here is SYNTHETIC. It comes from a hand-written formula, not from training a
model, and must never be reported as an experimental result. The formula only mimics the qualitative
behaviour we expect from YOLOv8-seg on cilia frames so the search loop, the budget rules and the agents can
be exercised in seconds without a GPU.

The mock follows the same budget contract as the real trainer:
- cost = overhead_seconds + epochs * seconds_per_epoch[(model, imgsz)]; it never sleeps;
- if the full cost does not fit into ``max_gpu_seconds`` it stops after the last epoch that fits
  (TRUNCATED, scored from the curve at that epoch, gpu_seconds <= grant);
- if not even one epoch fits it reports TIMEOUT (no score, gpu_seconds = grant);
- configs listed in ``oom_keys`` fail with FAILED_OOM after about ``overhead_seconds``.

It writes no files, except with ``write_weights=True`` (used by the campaign layer): then every scored trial
gets a tiny JSON placeholder ``trial_dir/weights/mock_weights.json`` with its sha256, so the freeze step's
hash checks can be exercised on a mock campaign. The placeholder is not a model and cannot be evaluated.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..core.types import EpochPoint, TrainResult, TrialConfig, TrialStatus

# Rough per-epoch cost on a consumer GPU: cheapest cell (n/512/10ep) ~75 s, most expensive (s/640/30ep) ~500 s,
# so a 1800 s search fits roughly 5-15 trials, like the real experiment.
DEFAULT_SECONDS_PER_EPOCH: dict[tuple[str, int], float] = {
    ("yolov8n-seg", 512): 5.5,
    ("yolov8n-seg", 640): 8.0,
    ("yolov8s-seg", 512): 11.0,
    ("yolov8s-seg", 640): 16.0,
    # exploratory extension (search space v2): invented like the rest, only so mock dry runs work
    ("yolov8m-seg", 512): 22.0,
    ("yolov8m-seg", 640): 32.0,
    ("yolo11n-seg", 512): 6.0,
    ("yolo11n-seg", 640): 8.5,
    ("yolo11s-seg", 512): 11.5,
    ("yolo11s-seg", 640): 16.5,
    ("yolo11m-seg", 512): 23.0,
    ("yolo11m-seg", 640): 33.0,
}

# --- synthetic response surface (val mask mAP50-95); all constants are invented, see module docstring ---
_PEAK = {"yolov8n-seg": 0.30, "yolov8s-seg": 0.36}  # asymptote at 512 px: the larger model is better
_PEAK.update({"yolov8m-seg": 0.37, "yolo11n-seg": 0.31, "yolo11s-seg": 0.365, "yolo11m-seg": 0.375})
_EPOCH_TAU = 9.0  # diminishing returns: 1 - exp(-epochs / tau)
_IMGSZ_GAIN_PER_PX = 1e-4  # 640 px is slightly better than 512 px (+0.0128)
_LR_OPT = 1e-3  # optimum learning rate; penalty is quadratic in log10 distance
_LR_PENALTY = 0.06
_S_HIGH_LR_PENALTY = 0.015  # the s model is slightly unstable at lr0 > 0.002
# augmentation effect = offset + slope * t, t = clip((epochs - 20) / 10, -1, 1):
# light helps short runs, heavy hurts short runs but helps 30-epoch runs.
_AUG = {"light": (0.0, -0.010), "default": (0.004, 0.0), "heavy": (-0.006, 0.022)}
_CURVE_K = 2.0  # shape of the within-run learning curve (concave, reaches the final value at the last epoch)


def _progress(fraction: float) -> float:
    """Fraction of the final score reached after ``fraction`` of the planned epochs (0 -> 0, 1 -> 1).
    A truncated run therefore scores lower than the same run completed."""
    return (1.0 - math.exp(-_CURVE_K * fraction)) / (1.0 - math.exp(-_CURVE_K))


class MockTrainer:
    """Deterministic given (config, seed). Overrides are recorded in ``applied_args`` but do not change
    the synthetic surface."""

    kind = "mock"

    def __init__(
        self,
        *,
        noise_sd: float = 0.01,
        oom_keys: set[str] | None = None,
        seconds_per_epoch: dict[tuple[str, int], float] | None = None,
        overhead_seconds: float = 20.0,
        write_weights: bool = False,
    ) -> None:
        self.noise_sd = noise_sd
        self.write_weights = write_weights
        self.oom_keys = set(oom_keys or ())
        self.seconds_per_epoch = {**DEFAULT_SECONDS_PER_EPOCH, **(seconds_per_epoch or {})}
        self.overhead_seconds = overhead_seconds

    def expected_score(self, config: TrialConfig) -> float:
        """Noise-free val mask mAP50-95 of the COMPLETED run (useful in tests and demos)."""
        if config.model not in _PEAK or config.augmentation_profile not in _AUG:
            raise ValueError(f"mock trainer has no surface for {config.short()}")
        score = _PEAK[config.model] * (1.0 - math.exp(-config.epochs / _EPOCH_TAU))
        score += _IMGSZ_GAIN_PER_PX * (config.imgsz - 512)
        offset, slope = _AUG[config.augmentation_profile]
        score += offset + slope * float(np.clip((config.epochs - 20) / 10, -1.0, 1.0))
        score -= _LR_PENALTY * math.log10(config.lr0 / _LR_OPT) ** 2
        if config.model == "yolov8s-seg" and config.lr0 > 2e-3:
            score -= _S_HIGH_LR_PENALTY
        return score

    def run_trial(
        self,
        config: TrialConfig,
        max_gpu_seconds: float,
        seed: int,
        *,
        trial_dir: Path,
        overrides: dict[str, Any] | None = None,
    ) -> TrainResult:
        applied = {**config.model_dump(), "seed": seed, **(overrides or {})}
        if config.key() in self.oom_keys:
            return TrainResult(
                status=TrialStatus.FAILED_OOM,
                gpu_seconds=min(self.overhead_seconds, max_gpu_seconds),
                applied_args=applied,
                error="oom",
            )

        per_epoch = self.seconds_per_epoch.get((config.model, config.imgsz))
        if per_epoch is None:
            raise ValueError(f"mock trainer has no cost for ({config.model}, {config.imgsz})")
        # epochs that fit into the grant; the tiny epsilon protects exact fits such as 75 s = 20 + 10 * 5.5
        fit = math.floor((max_gpu_seconds - self.overhead_seconds) / per_epoch + 1e-9)
        n_epochs = min(config.epochs, fit)
        if n_epochs < 1:
            return TrainResult(
                status=TrialStatus.TIMEOUT, gpu_seconds=max_gpu_seconds, applied_args=applied, error="timeout"
            )

        # one seeded noise draw per (config, seed): a truncated run is an exact prefix of the full run
        rng = np.random.default_rng([seed, int(config.key(), 16)])
        final = float(np.clip(self.expected_score(config) + rng.normal(0.0, self.noise_sd), 0.01, 0.9))
        curve = []
        for epoch in range(1, n_epochs + 1):
            p = _progress(epoch / config.epochs)
            m = final * p
            train_loss = 2.8 - 1.6 * p
            curve.append(
                EpochPoint(
                    epoch=epoch,
                    seconds=round(epoch * per_epoch, 3),
                    val_mask_map50_95=round(m, 4),
                    val_mask_map50=round(min(0.94, 2.2 * m), 4),
                    train_seg_loss=round(train_loss, 4),
                    val_seg_loss=round(train_loss + 0.3, 4),
                )
            )
        # the curve rises monotonically, so best.pt is the last completed epoch
        score = round(final * _progress(n_epochs / config.epochs), 4)
        weights_path, weights_sha256 = None, None
        if self.write_weights:
            weights_path, weights_sha256 = self._write_placeholder(trial_dir, applied, n_epochs, score)
        return TrainResult(
            status=TrialStatus.COMPLETED if n_epochs == config.epochs else TrialStatus.TRUNCATED,
            gpu_seconds=min(max_gpu_seconds, round(self.overhead_seconds + n_epochs * per_epoch, 3)),
            epochs_completed=n_epochs,
            val_mask_map50_95=score,
            val_mask_map50=round(min(0.94, 2.2 * score), 4),
            val_box_map50_95=round(score + 0.03, 4),
            curve=curve,
            applied_args=applied,
            weights_path=weights_path,
            weights_sha256=weights_sha256,
        )

    @staticmethod
    def _write_placeholder(
        trial_dir: Path, applied: dict[str, Any], epochs: int, score: float
    ) -> tuple[str, str]:
        """A clearly synthetic stand-in for best.pt (see module docstring)."""
        path = Path(trial_dir) / "weights" / "mock_weights.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"synthetic": True, "applied_args": applied, "epochs": epochs, "score": score}
        data = json.dumps(payload, sort_keys=True).encode()
        path.write_bytes(data)
        return str(path.resolve()), hashlib.sha256(data).hexdigest()
