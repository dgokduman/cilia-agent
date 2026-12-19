"""Pure helpers that read Ultralytics metrics by key name (unit-testable without torch or a GPU).

Key names verified in the installed ultralytics 8.4.239:
- ``DetMetrics.keys`` builds ``metrics/<name>(<B|M>)``: B = box, M = mask (utils/metrics.py).
- In training mode the validator returns ``{**stats, **trainer.label_loss_items(loss, prefix="val")}`` so the
  per-epoch ``trainer.metrics`` dict also holds ``val/seg_loss`` (engine/validator.py).
- ``v8SegmentationLoss.loss_names = ("box_loss", "seg_loss", "cls_loss", "dfl_loss", "sem_loss")`` and
  ``trainer.tloss`` is a dict keyed by those bare names (utils/loss.py, engine/trainer.py).
- ``SegmentMetrics.seg.map`` / ``.seg.map50`` / ``.seg.mp`` / ``.seg.mr`` / ``.box.map`` are the mask
  mAP50-95, mask mAP50, mask mean precision, mask mean recall and box mAP50-95 (utils/metrics.py ``Metric``).

Every helper returns ``None`` instead of NaN/inf, so a broken run can never produce a fake score.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

MASK_MAP50_95 = "metrics/mAP50-95(M)"
MASK_MAP50 = "metrics/mAP50(M)"
BOX_MAP50_95 = "metrics/mAP50-95(B)"
MASK_PRECISION = "metrics/precision(M)"
MASK_RECALL = "metrics/recall(M)"
VAL_SEG_LOSS = "val/seg_loss"
SEG_LOSS = "seg_loss"


def finite_or_none(value: Any) -> float | None:
    """float(value) if it is a finite number (also 0-d tensors / numpy scalars), else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError, RuntimeError):  # RuntimeError: multi-element tensor
        return None
    return x if math.isfinite(x) else None


def epoch_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float | None]:
    """Per-epoch validation numbers from ``trainer.metrics`` (the dict available in on_fit_epoch_end)."""
    metrics = metrics or {}
    return {
        "val_mask_map50_95": finite_or_none(metrics.get(MASK_MAP50_95)),
        "val_mask_map50": finite_or_none(metrics.get(MASK_MAP50)),
        "val_seg_loss": finite_or_none(metrics.get(VAL_SEG_LOSS)),
        "val_mask_precision": finite_or_none(metrics.get(MASK_PRECISION)),
        "val_mask_recall": finite_or_none(metrics.get(MASK_RECALL)),
    }


def loss_value(losses: Mapping[str, Any] | None, name: str = SEG_LOSS) -> float | None:
    """One loss component from ``trainer.tloss`` (bare keys) or a ``label_loss_items`` dict (prefixed keys)."""
    if not losses:
        return None
    if name in losses:
        return finite_or_none(losses[name])
    for key, value in losses.items():
        if key.endswith("/" + name):
            return finite_or_none(value)
    return None


def seg_metrics_summary(seg_metrics: Any) -> dict[str, float | None]:
    """Numbers of one validation pass from a ``SegmentMetrics`` object (the return value of ``YOLO.val``)."""
    seg = getattr(seg_metrics, "seg", None)
    box = getattr(seg_metrics, "box", None)
    return {
        "mask_map50_95": finite_or_none(getattr(seg, "map", None)),
        "mask_map50": finite_or_none(getattr(seg, "map50", None)),
        "mask_precision": finite_or_none(getattr(seg, "mp", None)),
        "mask_recall": finite_or_none(getattr(seg, "mr", None)),
        "box_map50_95": finite_or_none(getattr(box, "map", None)),
    }


def final_scores(validation: Any) -> dict[str, float | None]:
    """TrainResult score fields from a ``validate_weights`` dict (or, for convenience, a ``SegmentMetrics``)."""
    v = validation if isinstance(validation, Mapping) else seg_metrics_summary(validation)
    return {
        "val_mask_map50_95": finite_or_none(v.get("mask_map50_95")),
        "val_mask_map50": finite_or_none(v.get("mask_map50")),
        "val_box_map50_95": finite_or_none(v.get("box_map50_95")),
    }
