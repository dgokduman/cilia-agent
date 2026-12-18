"""THE validation call: used for the re-validation of best.pt in the training worker (the selection score) and
for the one-shot test evaluation, so validation and test numbers come from identical code and arguments.

Facts verified in the installed ultralytics 8.4.239:
- ``YOLO(w).val(**kw)`` merges ``{imgsz, data, task, single_cls from the checkpoint, rect=True, **kw,
  mode="val"}`` (engine/model.py), so every other argument is the ``cfg/default.yaml`` value: conf 0.001,
  iou 0.7, ``quantize`` None.
- ``quantize=None`` -> ``AutoBackend(fp16=False)``: FP32 inference on every device. (Ultralytics' own
  ``final_eval`` reuses the training validator, whose ``quantize`` is 16 after an AMP training on CUDA, i.e. FP16;
  that pass is skipped by the worker so it cannot disagree with the test evaluation.)
- ``max_det`` given explicitly is kept even if an image has more objects (``DetectionValidator._check_max_det``
  only raises the default); ``overlap_mask`` only matters during training but is pinned anyway.
- On cpu/mps the validator sets ``workers=0`` itself; workers never change the numbers (no augmentation).

Only numbers leave this function; nothing path-like is returned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .metrics import seg_metrics_summary
from .ultra_env import default_cache_dir, isolate_ultralytics

VALIDATION_KEYS = (
    "mask_map50_95",
    "mask_map50",
    "mask_precision",
    "mask_recall",
    "box_map50_95",
    "n_images",
)


def validation_kwargs(
    data_yaml: str | Path,
    *,
    split: str,
    imgsz: int,
    device: str,
    batch: int,
    max_det: int,
    workers: int = 2,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Arguments passed to ``YOLO(weights).val``. Separate so tests can check them without torch."""
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', not {split!r}")
    project = Path(save_dir) if save_dir else default_cache_dir() / "runs" / "validate"
    return {
        "data": str(data_yaml),
        "split": split,
        "imgsz": int(imgsz),
        "device": str(device),
        "batch": int(batch),
        "max_det": int(max_det),
        "workers": int(workers),
        "overlap_mask": False,
        "quantize": None,  # FP32 everywhere (see module docstring)
        "rect": True,  # Ultralytics' val default, pinned
        "plots": False,
        "save_json": False,
        "save_txt": False,
        "verbose": False,
        "project": str(project.resolve()),  # absolute: never under <repo>/runs or site-packages/tests
        "name": split,
        "exist_ok": True,  # reuse one directory (nothing is written into it: no plots, json or txt)
    }


def validate_weights(
    weights: str | Path,
    data_yaml: str | Path,
    *,
    split: str,
    imgsz: int,
    device: str,
    batch: int,
    max_det: int,
    workers: int = 2,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate ``weights`` on ``split`` of ``data_yaml``.

    Returns ``mask_map50_95``, ``mask_map50``, ``mask_precision``, ``mask_recall``, ``box_map50_95`` (float, or
    None if not finite) and ``n_images`` (images validated, int or None).
    """
    kwargs = validation_kwargs(
        data_yaml,
        split=split,
        imgsz=imgsz,
        device=device,
        batch=batch,
        max_det=max_det,
        workers=workers,
        save_dir=save_dir,
    )
    isolate_ultralytics()  # before the first ultralytics import; a no-op if the process is already isolated
    from ultralytics import YOLO

    seen: dict[str, int] = {}

    def on_val_end(validator: Any) -> None:
        seen["n_images"] = int(validator.seen)

    model = YOLO(str(weights))
    model.add_callback("on_val_end", on_val_end)
    metrics = model.val(**kwargs)
    return {**seg_metrics_summary(metrics), "n_images": seen.get("n_images")}
