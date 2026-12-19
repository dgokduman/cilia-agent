"""Pure helpers for scripts/diagnose_main_v1.py (no torch / ultralytics imports; unit-tested in
tests/test_diagnostics.py).

Contents:
- non-executing pickle safety scan of a torch zip checkpoint (``scan_torch_zip``),
- learning-curve statistics of one Ultralytics ``results.csv`` (``curve_summary``),
- Ultralytics fitness definitions of 8.3.15 and 8.4.239 (for best-epoch selection comparisons),
- YOLO-seg polygon label statistics (``parse_label_text``, ``polygon_checks``, ``label_split_stats``).

Nothing here prints; callers decide what is aggregated. Per-image values never leave these functions except
as aggregates (``label_split_stats`` returns counts / quantiles and anonymised group indices only).
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import pickletools
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

# ----------------------------------------------------------------------------------------------------------
# hashing


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------
# pickle safety scan (never unpickles)

ALLOWED_MODULE_PREFIXES = ("ultralytics", "torch", "collections", "numpy", "pathlib", "datetime")
ALLOWED_EXACT = {
    ("builtins", "set"),
    ("builtins", "getattr"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "slice"),
    ("__builtin__", "set"),
    ("__builtin__", "getattr"),
    ("__builtin__", "dict"),
    ("__builtin__", "list"),
    ("__builtin__", "tuple"),
    ("__builtin__", "slice"),
    ("copyreg", "_reconstructor"),
    ("_codecs", "encode"),
    ("types", "SimpleNamespace"),
}
_STRING_OPS = {
    "SHORT_BINUNICODE",
    "BINUNICODE",
    "BINUNICODE8",
    "UNICODE",
    "SHORT_BINSTRING",
    "BINSTRING",
    "STRING",
}
_MEMO_PUT_OPS = {"BINPUT", "LONG_BINPUT", "PUT"}
_MEMO_GET_OPS = {"BINGET", "LONG_BINGET", "GET"}
_NO_PUSH_OPS = {"PROTO", "FRAME", "MEMOIZE", "STOP", *_MEMO_PUT_OPS}
_EXT_OPS = {"EXT1", "EXT2", "EXT4"}


def is_allowed_global(module: str, name: str) -> bool:
    """Allow-list from the diagnosis brief: ultralytics/torch/collections/numpy/pathlib/datetime modules plus a
    few exact builtins. ``numpy.core.multiarray`` and ``numpy._core`` are covered by the ``numpy`` prefix."""
    if (module, name) in ALLOWED_EXACT:
        return True
    root = module.split(".", 1)[0]
    return root in ALLOWED_MODULE_PREFIXES


def scan_pickle_bytes(data: bytes) -> dict[str, Any]:
    """List every global a pickle would import, WITHOUT executing it (``pickletools.genops`` only).

    STACK_GLOBAL takes its module/name from the two most recent pushes; the memo is tracked for strings so
    ``BINGET`` re-uses resolve. Anything that cannot be resolved to two strings is counted as ``unresolved``
    (fail closed: the caller must treat unresolved > 0 like a disallowed global). Extension-registry opcodes
    (EXT1/2/4) are also unresolved.
    """
    recent: list[str | None] = []  # one entry per pushed value: the string, or None for non-strings
    memo: dict[int, str | None] = {}
    found: Counter[str] = Counter()
    unresolved = 0
    for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
        name = op.name
        if name in _STRING_OPS:
            recent.append(arg if isinstance(arg, str) else arg.decode("latin-1") if isinstance(arg, bytes) else None)
        elif name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in _MEMO_PUT_OPS:
            memo[int(arg)] = recent[-1] if recent else None
        elif name in _MEMO_GET_OPS:
            recent.append(memo.get(int(arg)))
        elif name in ("GLOBAL", "INST"):
            module, _, attr = str(arg).partition(" ")
            found[f"{module}.{attr}"] += 1
            recent.append(None)
        elif name == "STACK_GLOBAL":
            if len(recent) >= 2 and isinstance(recent[-2], str) and isinstance(recent[-1], str):
                found[f"{recent[-2]}.{recent[-1]}"] += 1
            else:
                unresolved += 1
            recent.append(None)
        elif name in _EXT_OPS:
            unresolved += 1
            recent.append(None)
        elif name not in _NO_PUSH_OPS:
            recent.append(None)
    disallowed = []
    for key in sorted(found):
        module, _, attr = key.rpartition(".")
        if not is_allowed_global(module, attr):
            disallowed.append(key)
    return {"globals": sorted(found), "counts": dict(found), "disallowed": disallowed, "unresolved": unresolved}


def scan_torch_zip(path: str | Path) -> dict[str, Any]:
    """Scan every ``*.pkl`` member of a torch zip checkpoint (normally ``<prefix>/data.pkl``)."""
    merged: dict[str, Any] = {"globals": set(), "disallowed": set(), "unresolved": 0, "pickles": 0}
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".pkl")]
        for member in members:
            res = scan_pickle_bytes(zf.read(member))
            merged["globals"].update(res["globals"])
            merged["disallowed"].update(res["disallowed"])
            merged["unresolved"] += res["unresolved"]
            merged["pickles"] += 1
    safe = merged["pickles"] > 0 and not merged["disallowed"] and merged["unresolved"] == 0
    return {
        "pickles": merged["pickles"],
        "globals": sorted(merged["globals"]),
        "disallowed": sorted(merged["disallowed"]),
        "unresolved": merged["unresolved"],
        "verdict": "PASS" if safe else "FAIL",
    }


# ----------------------------------------------------------------------------------------------------------
# learning curves

MASK_MAP = "metrics/mAP50-95(M)"
MASK_MAP50 = "metrics/mAP50(M)"
BOX_MAP = "metrics/mAP50-95(B)"
BOX_MAP50 = "metrics/mAP50(B)"


def read_results_csv(path: str | Path) -> dict[str, list[float]]:
    """Columns of an Ultralytics results.csv (header names stripped; 8.3 pads them with spaces)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        cols: dict[str, list[float]] = {h: [] for h in header}
        for row in reader:
            if not row:
                continue
            for h, v in zip(header, row, strict=False):
                try:
                    cols[h].append(float(v))
                except ValueError:
                    cols[h].append(float("nan"))
    return cols


def ols_slope(y: Sequence[float]) -> tuple[float, float]:
    """OLS slope per step of ``y`` against 0..n-1 and its standard error (nan if n < 3)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 2:
        return float("nan"), float("nan")
    x = np.arange(n, dtype=float)
    xm = x - x.mean()
    sxx = float((xm**2).sum())
    slope = float((xm * (y - y.mean())).sum() / sxx)
    if n < 3:
        return slope, float("nan")
    resid = y - (y.mean() + slope * xm)
    se = math.sqrt(float((resid**2).sum()) / (n - 2) / sxx)
    return slope, se


def fitness_v8_3(row: Mapping[str, float]) -> float:
    """Ultralytics 8.3.15 SegmentMetrics.fitness: sum over box and mask of 0.1*mAP50 + 0.9*mAP50-95."""
    return sum(0.1 * row[m50] + 0.9 * row[m] for m50, m in ((BOX_MAP50, BOX_MAP), (MASK_MAP50, MASK_MAP)))


def fitness_v8_4(row: Mapping[str, float]) -> float:
    """Ultralytics 8.4.239 SegmentMetrics.fitness: box mAP50-95 + mask mAP50-95."""
    return row[BOX_MAP] + row[MASK_MAP]


def window_size(n_epochs: int) -> int:
    """Tail window for slopes: max(5, ceil(30 % of the epochs)), never more than the run."""
    return min(n_epochs, max(5, math.ceil(0.3 * n_epochs)))


def _mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if math.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def curve_summary(cols: Mapping[str, Sequence[float]], epochs_requested: int | None = None) -> dict[str, Any]:
    """Statistics of one training curve.

    - best epoch by mask mAP50-95, and the epochs Ultralytics 8.4 / 8.3 fitness would have picked for best.pt,
    - final vs best mask/box mAP50 and mAP50-95,
    - OLS slope of mask mAP50-95 over the last 5 epochs and over the last max(5, 30 %) epochs (+ t-statistic),
    - gain of the last third: mean of the last 3 epochs minus mean of the 3 epochs ending at 2/3 of the run,
    - train vs val seg-loss trend in the tail window (OLS slopes) and val seg-loss rise from its minimum,
    - flags: ``still_improving`` (tail slope > 0 with t >= 2 and best epoch in the last 20 %),
      ``overfitting`` (val seg loss in the tail rises while train seg loss falls, or the final mask mAP50-95 is
      > 0.02 below the best, which happened at < 80 % of the run).
    """
    m = np.asarray(cols[MASK_MAP], dtype=float)
    n = len(m)
    if n == 0:
        raise ValueError("empty curve")
    m50 = np.asarray(cols.get(MASK_MAP50, [np.nan] * n), dtype=float)
    b = np.asarray(cols.get(BOX_MAP, [np.nan] * n), dtype=float)
    b50 = np.asarray(cols.get(BOX_MAP50, [np.nan] * n), dtype=float)
    tl = np.asarray(cols.get("train/seg_loss", [np.nan] * n), dtype=float)
    vl = np.asarray(cols.get("val/seg_loss", [np.nan] * n), dtype=float)
    rows = [{MASK_MAP: m[i], MASK_MAP50: m50[i], BOX_MAP: b[i], BOX_MAP50: b50[i]} for i in range(n)]
    best_i = int(np.nanargmax(m))
    f84_i = int(np.nanargmax([fitness_v8_4(r) for r in rows])) if np.isfinite(b).all() else best_i
    f83_i = int(np.nanargmax([fitness_v8_3(r) for r in rows])) if np.isfinite(b50).all() else best_i
    w = window_size(n)
    slope5, se5 = ols_slope(m[-min(5, n) :])
    slope_w, se_w = ols_slope(m[-w:])
    t_w = slope_w / se_w if se_w and math.isfinite(se_w) and se_w > 0 else float("nan")
    k = round(2 * n / 3)
    gain_last_third = _mean(m[-3:]) - _mean(m[max(0, k - 3) : k]) if n >= 6 else float("nan")
    gain_last_third50 = _mean(m50[-3:]) - _mean(m50[max(0, k - 3) : k]) if n >= 6 else float("nan")
    tl_slope, _ = ols_slope(tl[-w:])
    vl_slope, vl_se = ols_slope(vl[-w:])
    vl_min_i = int(np.nanargmin(vl)) if np.isfinite(vl).any() else -1
    vl_rise = float(vl[-1] - vl[vl_min_i]) if vl_min_i >= 0 else float("nan")
    best_frac = (best_i + 1) / n
    still_improving = bool(slope_w > 0 and math.isfinite(t_w) and t_w >= 2 and best_frac >= 0.8)
    drop = float(m[best_i] - m[-1])
    loss_divergence = bool(
        math.isfinite(vl_slope) and vl_slope > 0 and math.isfinite(tl_slope) and tl_slope < 0
        and (not math.isfinite(vl_se) or vl_se == 0 or vl_slope / vl_se >= 2)
    )
    overfitting = bool(loss_divergence or (drop > 0.02 and best_frac < 0.8))
    return {
        "epochs_completed": n,
        "epochs_requested": epochs_requested,
        "truncated": bool(epochs_requested is not None and n < epochs_requested),
        "best_epoch": best_i + 1,
        "best_epoch_frac": best_frac,
        "best_epoch_fitness84": f84_i + 1,
        "best_epoch_fitness83": f83_i + 1,
        "mask_map_at_fitness84": float(m[f84_i]),
        "mask_map_at_fitness83": float(m[f83_i]),
        "mask_map50_95_best": float(m[best_i]),
        "mask_map50_95_final": float(m[-1]),
        "mask_map50_best": float(np.nanmax(m50)),
        "mask_map50_final": float(m50[-1]),
        "mask_map50_at_best": float(m50[best_i]),
        "box_map50_95_final": float(b[-1]),
        "box_map50_final": float(b50[-1]),
        "slope_last5": slope5,
        "slope_window": slope_w,
        "slope_window_t": t_w,
        "window": w,
        "gain_last_third": gain_last_third,
        "gain_last_third_map50": gain_last_third50,
        "train_seg_loss_slope_window": tl_slope,
        "val_seg_loss_slope_window": vl_slope,
        "val_seg_loss_min_epoch": vl_min_i + 1,
        "val_seg_loss_rise_from_min": vl_rise,
        "train_seg_loss_final": float(tl[-1]),
        "val_seg_loss_final": float(vl[-1]),
        "drop_best_to_final": drop,
        "still_improving": still_improving,
        "loss_divergence": loss_divergence,
        "overfitting": overfitting,
    }


# ----------------------------------------------------------------------------------------------------------
# YOLO-seg polygon labels

AREA_SMALL = 32**2  # COCO size buckets, in original-image pixels
AREA_MEDIUM = 96**2
TINY_AREA = 50.0
_GROUP_RE = re.compile(r"^g([0-9a-f]+)_f")


def parse_label_text(text: str) -> list[tuple[int, np.ndarray]]:
    """YOLO-seg label lines ``cls x1 y1 x2 y2 ...`` (normalised) -> [(cls, (k, 2) array)]. A line with an odd
    coordinate count keeps its even prefix (the dangling value is reported by ``polygon_checks`` as bad)."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        cls = int(float(parts[0]))
        vals = [float(v) for v in parts[1:]]
        pts = np.asarray(vals[: len(vals) // 2 * 2], dtype=float).reshape(-1, 2)
        out.append((cls, pts))
    return out


def polygon_area(pts: np.ndarray) -> float:
    """Shoelace area (absolute) of a (k, 2) polygon in the units of ``pts``."""
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)  # proper crossings only


def self_intersects(pts: np.ndarray, max_vertices: int = 400) -> bool | None:
    """True if two non-adjacent edges cross properly (None if the polygon is too large to check)."""
    k = len(pts)
    if k < 4:
        return False
    if k > max_vertices:
        return None
    edges = [(pts[i], pts[(i + 1) % k]) for i in range(k)]
    for i in range(k):
        for j in range(i + 2, k):
            if i == 0 and j == k - 1:
                continue
            if _segments_intersect(*edges[i], *edges[j]):
                return True
    return False


def polygon_checks(pts: np.ndarray, w: int, h: int) -> dict[str, Any]:
    """Per-polygon checks in pixel units of a ``w`` x ``h`` image."""
    px = pts * np.array([w, h], dtype=float)
    area = polygon_area(px)
    oob = bool(((pts < 0) | (pts > 1)).any())
    degenerate = len(pts) < 3 or area <= 1e-6
    return {
        "n_vertices": len(pts),
        "area_px": area,
        "out_of_bounds": oob,
        "degenerate": degenerate,
        "self_intersecting": self_intersects(px),
        "bbox_w": float(px[:, 0].max() - px[:, 0].min()) if len(px) else 0.0,
        "bbox_h": float(px[:, 1].max() - px[:, 1].min()) if len(px) else 0.0,
    }


def rasterize(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    """Boolean (h, w) mask of a normalised polygon (PIL, same convention as cv2.fillPoly up to edge pixels)."""
    from PIL import Image, ImageDraw

    img = Image.new("1", (w, h), 0)
    if len(pts) >= 3:
        ImageDraw.Draw(img).polygon([(float(x) * w, float(y) * h) for x, y in pts], fill=1, outline=1)
    return np.asarray(img, dtype=bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def size_bucket(area: float) -> str:
    return "small" if area < AREA_SMALL else "medium" if area < AREA_MEDIUM else "large"


def _quantiles(xs: Iterable[float], qs=(0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)) -> dict[str, float] | None:
    arr = np.asarray(list(xs), dtype=float)
    if arr.size == 0:
        return None
    return {f"q{int(q * 100):02d}": float(np.quantile(arr, q)) for q in qs} | {"mean": float(arr.mean())}


def group_of(stem: str) -> str | None:
    """Pseudonymous recording-group key of an anonymised stem ``g<hash>_f<hash>`` (never printed)."""
    mt = _GROUP_RE.match(stem)
    return mt.group(1) if mt else None


def label_split_stats(
    labels: Mapping[str, str], w: int, h: int, *, dup_iou: float = 0.9, overlap_iou: float = 0.0
) -> dict[str, Any]:
    """Aggregate label statistics of one split. ``labels`` maps anonymised stem -> label text.

    Returns counts and quantiles only. Recording groups are replaced by indices G1.. ordered by frame count
    (descending), so no stem or hash leaves this function.
    """
    per_img_counts: list[int] = []
    vertices: list[int] = []
    areas: list[float] = []
    buckets: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    group_frames: Counter[str] = Counter()
    group_inst: Counter[str] = Counter()
    pair_ious: list[float] = []
    imgs_with_overlap = 0
    inst_overlapping = 0
    overlap_px_frac: list[float] = []
    bbox_short: list[float] = []
    n_inst = 0
    for stem, text in labels.items():
        polys = parse_label_text(text)
        per_img_counts.append(len(polys))
        g = group_of(stem) or "?"
        group_frames[g] += 1
        group_inst[g] += len(polys)
        masks = []
        for cls, pts in polys:
            n_inst += 1
            if cls != 0:
                flags["non_zero_class"] += 1
            chk = polygon_checks(pts, w, h)
            vertices.append(chk["n_vertices"])
            areas.append(chk["area_px"])
            bbox_short.append(min(chk["bbox_w"], chk["bbox_h"]))
            buckets[size_bucket(chk["area_px"])] += 1
            flags["tiny_lt50px2"] += chk["area_px"] < TINY_AREA
            flags["out_of_bounds"] += chk["out_of_bounds"]
            flags["degenerate"] += chk["degenerate"]
            flags["self_intersecting"] += bool(chk["self_intersecting"])
            flags["self_intersection_unchecked"] += chk["self_intersecting"] is None
            masks.append(rasterize(pts, w, h))
        overlapped = set()
        any_overlap = False
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                iou = mask_iou(masks[i], masks[j])
                if iou > overlap_iou:
                    pair_ious.append(iou)
                    overlapped.update((i, j))
                    any_overlap = True
                if iou > dup_iou:
                    flags["duplicate_pairs_iou_gt_0.9"] += 1
        if masks:
            stack = np.stack(masks)
            cover = stack.sum(0)
            for i in overlapped:
                px = int(stack[i].sum())
                overlap_px_frac.append(float((stack[i] & (cover > 1)).sum() / px) if px else 0.0)
        inst_overlapping += len(overlapped)
        imgs_with_overlap += any_overlap
    order = sorted(group_frames, key=lambda g: (-group_frames[g], -group_inst[g]))
    groups = [
        {"group": f"G{i + 1}", "frames": group_frames[g], "instances": group_inst[g],
         "instances_per_frame": group_inst[g] / group_frames[g]}
        for i, g in enumerate(order)
    ]
    counts = np.asarray(per_img_counts, dtype=int)
    hist = Counter(int(c) for c in counts)
    return {
        "images": len(per_img_counts),
        "instances": n_inst,
        "images_with_0_labels": int((counts == 0).sum()),
        "instances_per_image": _quantiles(counts),
        "instances_per_image_hist": {str(k): hist[k] for k in sorted(hist)},
        "vertices_per_polygon": _quantiles(vertices),
        "area_px": _quantiles(areas),
        "bbox_short_side_px": _quantiles(bbox_short),
        "size_buckets": {k: buckets.get(k, 0) for k in ("small", "medium", "large")},
        "flags": {k: int(v) for k, v in sorted(flags.items())},
        "overlapping_pairs": len(pair_ious),
        "overlapping_pair_iou": _quantiles(pair_ious),
        "images_with_overlapping_instances": int(imgs_with_overlap),
        "instances_overlapping_another": int(inst_overlapping),
        "overlap_pixel_fraction_of_overlapping_instances": _quantiles(overlap_px_frac),
        "groups": groups,
        "group_instances_spread": _quantiles([g["instances"] for g in groups]),
        "group_frames_spread": _quantiles([g["frames"] for g in groups]),
    }
