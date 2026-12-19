"""Mask visualisation + per-image error analysis helpers for YOLO-seg instance segmentation.

Pure numpy / OpenCV / Pillow (no ultralytics, no torch), so the synthetic tests import it directly.

Conventions
-----------
* Polygons are float arrays of shape (N, 2) in ORIGINAL image pixel coordinates (x, y).
* Masks are boolean arrays of shape (K, H, W) at the original image size; ``rasterize_instances`` asserts it.
* Instance matching: one-to-one at mask IoU >= ``thr``. With scipy, the Hungarian algorithm on the weight
  ``B + IoU`` for valid pairs (B = min(K, M) + 1, 0 for pairs below ``thr``): this is a maximum-cardinality
  matching, ties broken by the largest total IoU. Without scipy: greedy by descending IoU.
* Pixel IoU / Dice are computed on the union masks; both are defined as 1.0 when GT and prediction are empty.
* P/R/F1 conventions per image: no GT and no prediction -> P = R = F1 = 1; GT but no prediction -> P undefined
  (NaN), R = F1 = 0; prediction but no GT -> P = F1 = 0, R undefined (NaN). Means skip NaN.
* Area buckets: GT instance pixel area (rasterised at the original size); small < t1 <= medium < t2 <= large.
  The default thresholds (t1, t2) are the 1/3 and 2/3 quantiles of all train-split GT instance areas.

Privacy: nothing in this module prints, logs or embeds file names. Callers decide what is written where.
"""

from __future__ import annotations

import html
import math
import random
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:  # optional: exact assignment
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover - exercised only without scipy
    _lsa = None

IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
GROUP_RE = re.compile(r"^g([0-9A-Za-z]+)_f")
BUCKETS = ("small", "medium", "large")

# RGB colours
GT_RGB = (40, 205, 70)  # green
PRED_RGB = (110, 90, 255)  # blue-purple
OVERLAP_RGB = (255, 225, 0)  # yellow
MISSED_RGB = (235, 35, 35)  # red    (GT only)
EXTRA_RGB = (255, 0, 230)  # magenta (prediction only)
FN_OUTLINE_RGB = (255, 140, 140)
FP_OUTLINE_RGB = (255, 150, 245)
HEADER_BG = (24, 24, 28)
HEADER_FG = (240, 240, 240)
HIST_FG = (255, 170, 60)
CMP_ALPHA = 0.85  # fill opacity in the comparison tile (over the dimmed grey image)
MAX_CONF_LABELS = 40  # more predicted instances than this: confidence labels are skipped (unreadable)


# ----------------------------------------------------------------------------------------------- dataset
def list_images(folder: Path) -> list[Path]:
    """Sorted image files (dot-files skipped). Order defines the stable image index."""
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMG_EXTS
    )


def group_of(stem: str) -> str:
    """Group id = the token after ``g`` in ``g{group}_f{hash}`` (a hash or an integer); ``"all"`` otherwise."""
    m = GROUP_RE.match(stem)
    return m.group(1) if m else "all"


def parse_yolo_seg(text: str, width: int, height: int) -> list[np.ndarray]:
    """YOLO-seg label text -> list of (N, 2) float32 pixel polygons. Lines with < 3 points are skipped."""
    polys: list[np.ndarray] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:  # class + at least 3 points
            continue
        vals = np.asarray(parts[1:], dtype=np.float64)
        if vals.size % 2:
            vals = vals[:-1]
        pts = vals.reshape(-1, 2) * np.array([width, height], dtype=np.float64)
        polys.append(pts.astype(np.float32))
    return polys


def read_gt(label_path: Path, width: int, height: int) -> list[np.ndarray]:
    if not label_path.is_file():
        return []
    return parse_yolo_seg(label_path.read_text(), width, height)


# ----------------------------------------------------------------------------------------------- masks
def _int_pts(poly: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)


def rasterize_instances(polys: Sequence[np.ndarray], height: int, width: int) -> np.ndarray:
    """One boolean mask per polygon, (K, H, W) at the given (original) size. Empty / degenerate -> all False."""
    out = np.zeros((len(polys), height, width), dtype=bool)
    canvas = np.zeros((height, width), dtype=np.uint8)
    for k, poly in enumerate(polys):
        p = np.asarray(poly)
        if p.ndim != 2 or p.shape[0] < 3:
            continue
        canvas[:] = 0
        cv2.fillPoly(canvas, [_int_pts(p)], 1)
        out[k] = canvas.astype(bool)
    assert out.shape[1:] == (height, width), "mask size must equal the image size"
    return out


def polygon_pixel_area(poly: np.ndarray, height: int, width: int) -> int:
    """Pixel count of ``rasterize_instances([poly], height, width)[0]`` computed on the bbox crop only."""
    p = np.asarray(poly)
    if p.ndim != 2 or p.shape[0] < 3:
        return 0
    pts = _int_pts(p)
    x0, y0 = max(int(pts[..., 0].min()), 0), max(int(pts[..., 1].min()), 0)
    x1, y1 = min(int(pts[..., 0].max()), width - 1), min(int(pts[..., 1].max()), height - 1)
    if x1 < x0 or y1 < y0:
        return 0
    canvas = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(canvas, [pts - np.array([x0, y0], dtype=np.int32)], 1)
    return int(canvas.sum())


def area_terciles(areas: Iterable[float]) -> tuple[float, float]:
    a = np.asarray([x for x in areas if x > 0], dtype=np.float64)
    if a.size == 0:
        raise ValueError("no instances to derive area terciles from")
    t1, t2 = np.quantile(a, [1 / 3, 2 / 3])
    return float(t1), float(t2)


def bucket_of(area: float, thresholds: tuple[float, float]) -> str:
    t1, t2 = thresholds
    return "small" if area < t1 else ("medium" if area < t2 else "large")


def _bboxes(masks: np.ndarray) -> list[tuple[int, int, int, int] | None]:
    boxes: list[tuple[int, int, int, int] | None] = []
    for m in masks:
        ys = np.flatnonzero(m.any(axis=1))
        if ys.size == 0:
            boxes.append(None)
            continue
        xs = np.flatnonzero(m.any(axis=0))
        boxes.append((int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1))
    return boxes


def intersection_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(K, M) pixel intersections, computed on overlapping bbox crops only."""
    inter = np.zeros((len(gt), len(pred)), dtype=np.int64)
    gb, pb = _bboxes(gt), _bboxes(pred)
    for i, a in enumerate(gb):
        if a is None:
            continue
        for j, b in enumerate(pb):
            if b is None:
                continue
            y0, y1, x0, x1 = max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])
            if y1 <= y0 or x1 <= x0:
                continue
            inter[i, j] = np.count_nonzero(gt[i, y0:y1, x0:x1] & pred[j, y0:y1, x0:x1])
    return inter


def iou_from_inter(inter: np.ndarray, area_gt: np.ndarray, area_pred: np.ndarray) -> np.ndarray:
    union = area_gt[:, None] + area_pred[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    return iou.astype(np.float64)


def match_instances(
    iou: np.ndarray, thr: float = 0.5, use_scipy: bool = True
) -> list[tuple[int, int, float]]:
    """One-to-one matches (gt_index, pred_index, iou) with iou >= thr. See the module docstring."""
    if iou.size == 0:
        return []
    valid = iou >= thr
    if not valid.any():
        return []
    if use_scipy and _lsa is not None:
        big = float(min(iou.shape) + 1)
        weight = np.where(valid, big + iou, 0.0)
        rows, cols = _lsa(weight, maximize=True)
        pairs = [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols, strict=True) if valid[r, c]]
    else:
        cand = sorted(
            ((float(iou[r, c]), int(r), int(c)) for r, c in zip(*np.nonzero(valid), strict=True)),
            reverse=True,
        )
        used_r: set[int] = set()
        used_c: set[int] = set()
        pairs = []
        for v, r, c in cand:
            if r in used_r or c in used_c:
                continue
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c, v))
    return sorted(pairs)


def _safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def nanmean(values: Iterable[float]) -> float:
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def compute_image_metrics(
    gt: np.ndarray,
    pred: np.ndarray,
    thresholds: tuple[float, float],
    pred_conf: np.ndarray | None = None,
    thr: float = 0.5,
    use_scipy: bool = True,
) -> tuple[dict, list[tuple[int, int, float]]]:
    """Per-image metrics for (K, H, W) GT and (M, H, W) prediction masks. Returns (metrics, matches)."""
    assert gt.ndim == 3 and pred.ndim == 3 and gt.shape[1:] == pred.shape[1:], "mask shapes differ"
    k, m = len(gt), len(pred)
    area_gt = gt.reshape(k, -1).sum(axis=1).astype(np.int64) if k else np.zeros(0, np.int64)
    area_pred = pred.reshape(m, -1).sum(axis=1).astype(np.int64) if m else np.zeros(0, np.int64)
    inter = intersection_matrix(gt, pred)
    iou = iou_from_inter(inter, area_gt, area_pred)
    matches = match_instances(iou, thr, use_scipy=use_scipy)
    tp = len(matches)
    fp, fn = m - tp, k - tp

    if k == 0 and m == 0:
        precision = recall = f1 = 1.0
    else:
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn)

    ug = gt.any(axis=0) if k else np.zeros(gt.shape[1:], bool)
    up = pred.any(axis=0) if m else np.zeros(gt.shape[1:], bool)
    overlap = int(np.count_nonzero(ug & up))
    gpx, ppx = int(np.count_nonzero(ug)), int(np.count_nonzero(up))
    union = gpx + ppx - overlap
    pixel_iou = overlap / union if union else 1.0
    dice = 2 * overlap / (gpx + ppx) if (gpx + ppx) else 1.0

    matched_g = {g for g, _, _ in matches}
    matched_p = {p for _, p, _ in matches}
    met: dict = {
        "n_gt": k,
        "n_pred": m,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pixel_iou": pixel_iou,
        "dice": dice,
        "matched_mean_iou": nanmean(v for _, _, v in matches),
        "gt_px": gpx,
        "pred_px": ppx,
        "overlap_px": overlap,
        "missed_px": gpx - overlap,
        "extra_px": ppx - overlap,
    }
    for b in BUCKETS:
        met[f"n_gt_{b}"] = 0
        met[f"tp_{b}"] = 0
        met[f"fp_{b}"] = 0
    for g in range(k):
        b = bucket_of(area_gt[g], thresholds)
        met[f"n_gt_{b}"] += 1
        met[f"tp_{b}"] += int(g in matched_g)
    for p in range(m):
        if p not in matched_p:
            met[f"fp_{bucket_of(area_pred[p], thresholds)}"] += 1
    for b in BUCKETS:
        met[f"recall_{b}"] = _safe_div(met[f"tp_{b}"], met[f"n_gt_{b}"])

    # over-merging / splitting diagnostics (intersection over the smaller object's own area >= 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        cover_gt = np.where(area_gt[:, None] > 0, inter / np.maximum(area_gt[:, None], 1), 0.0)
        cover_pred = np.where(area_pred[None, :] > 0, inter / np.maximum(area_pred[None, :], 1), 0.0)
    met["n_merged_pred"] = int(((cover_gt >= 0.5).sum(axis=0) >= 2).sum()) if k and m else 0
    met["n_split_gt"] = int(((cover_pred >= 0.5).sum(axis=1) >= 2).sum()) if k and m else 0

    if pred_conf is not None and len(pred_conf) == m:
        met["mean_conf_tp"] = nanmean(float(pred_conf[p]) for p in matched_p)
        met["mean_conf_fp"] = nanmean(float(pred_conf[p]) for p in range(m) if p not in matched_p)
    else:
        met["mean_conf_tp"] = met["mean_conf_fp"] = float("nan")
    return met, matches


MEAN_KEYS = (
    "n_gt",
    "n_pred",
    "tp",
    "fp",
    "fn",
    "precision",
    "recall",
    "f1",
    "pixel_iou",
    "dice",
    "matched_mean_iou",
    "recall_small",
    "recall_medium",
    "recall_large",
    "n_merged_pred",
    "n_split_gt",
    "mean_conf_tp",
    "mean_conf_fp",
)


def aggregate(rows: Sequence[dict]) -> dict:
    """Means over images (NaN-skipping, with the count of defined values) + micro-aggregated counts."""
    means = {k: nanmean(r[k] for r in rows) for k in MEAN_KEYS}
    defined = {k: sum(1 for r in rows if not math.isnan(float(r[k]))) for k in MEAN_KEYS}
    s = {
        k: int(sum(r[k] for r in rows))
        for k in ("tp", "fp", "fn", "n_gt", "n_pred", "gt_px", "pred_px", "overlap_px")
    }
    for b in BUCKETS:
        for k in (f"n_gt_{b}", f"tp_{b}", f"fp_{b}"):
            s[k] = int(sum(r[k] for r in rows))
    union = s["gt_px"] + s["pred_px"] - s["overlap_px"]
    micro = {
        "tp": s["tp"],
        "fp": s["fp"],
        "fn": s["fn"],
        "n_gt": s["n_gt"],
        "n_pred": s["n_pred"],
        "precision": _safe_div(s["tp"], s["tp"] + s["fp"]),
        "recall": _safe_div(s["tp"], s["tp"] + s["fn"]),
        "f1": _safe_div(2 * s["tp"], 2 * s["tp"] + s["fp"] + s["fn"]),
        "pixel_iou": s["overlap_px"] / union if union else 1.0,
        "dice": 2 * s["overlap_px"] / (s["gt_px"] + s["pred_px"]) if (s["gt_px"] + s["pred_px"]) else 1.0,
    }
    buckets = {
        b: {
            "n_gt": s[f"n_gt_{b}"],
            "tp": s[f"tp_{b}"],
            "fp": s[f"fp_{b}"],
            "recall": _safe_div(s[f"tp_{b}"], s[f"n_gt_{b}"]),
        }
        for b in BUCKETS
    }
    nonempty = [r for r in rows if r["n_gt"] > 0]
    means_gt_nonempty = {k: nanmean(r[k] for r in nonempty) for k in ("pixel_iou", "dice", "f1")}
    empty = {
        "n_gt_empty": sum(1 for r in rows if r["n_gt"] == 0),
        "n_both_empty": sum(1 for r in rows if r["n_gt"] == 0 and r["n_pred"] == 0),
        "n_gt_empty_with_pred": sum(1 for r in rows if r["n_gt"] == 0 and r["n_pred"] > 0),
        "n_gt_without_pred": sum(1 for r in rows if r["n_gt"] > 0 and r["n_pred"] == 0),
    }
    return {
        "n_images": len(rows),
        "means": means,
        "means_gt_nonempty": means_gt_nonempty,
        "empty_images": empty,
        "n_defined": defined,
        "micro": micro,
        "buckets": buckets,
    }


# ----------------------------------------------------------------------------------------------- sampling
def group_balanced_sample(stems: Sequence[str], n: int, seed: int) -> list[int]:
    """Round-robin over groups (group order shuffled with ``seed``), seeded shuffle within each group."""
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(stems):
        groups.setdefault(group_of(s), []).append(i)
    order = sorted(groups, key=lambda g: (len(g), g))
    random.Random(f"order:{seed}").shuffle(order)
    queues = []
    for g in order:
        idx = list(groups[g])
        random.Random(f"group:{seed}:{g}").shuffle(idx)
        queues.append(idx)
    out: list[int] = []
    n = min(n, len(stems))
    while len(out) < n:
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def select_extremes(scores: dict[int, float], exclude: Iterable[int], k: int) -> tuple[list[int], list[int]]:
    """k highest and k lowest scored indices outside ``exclude`` (disjoint; ties broken by index)."""
    ex = set(exclude)
    cand = [i for i in sorted(scores) if i not in ex]
    high = sorted(cand, key=lambda i: (-scores[i], i))[:k]
    rest = [i for i in cand if i not in set(high)]
    low = sorted(rest, key=lambda i: (scores[i], i))[:k]
    return high, low


# ----------------------------------------------------------------------------------------------- demo model
def perturb_polygons(
    gt_polys: Sequence[np.ndarray],
    height: int,
    width: int,
    rng: np.random.Generator,
    p_drop: float = 0.15,
    fake_frac: float = 0.12,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Fake 'prediction' for checking the rendering: GT polygons scaled (mostly dilated), shifted and
    vertex-jittered, some dropped, plus a few fake elliptical instances. Returns (polygons, confidences)."""
    out: list[np.ndarray] = []
    sizes = []
    for poly in gt_polys:
        p = np.asarray(poly, dtype=np.float64)
        if p.shape[0] < 3:
            continue
        span = max(float(np.ptp(p[:, 0])), float(np.ptp(p[:, 1])), 2.0)
        sizes.append(span)
        if rng.random() < p_drop:
            continue
        c = p.mean(axis=0)
        scale = rng.uniform(0.9, 1.25)
        shift = rng.normal(0, 0.08 * span, size=2)
        jitter = rng.normal(0, 0.03 * span, size=p.shape)
        q = (p - c) * scale + c + shift + jitter
        q[:, 0] = np.clip(q[:, 0], 0, width - 1)
        q[:, 1] = np.clip(q[:, 1], 0, height - 1)
        out.append(q.astype(np.float32))
    n_fake = int(rng.binomial(max(len(gt_polys), 1), fake_frac)) + (1 if rng.random() < 0.5 else 0)
    med = float(np.median(sizes)) if sizes else 0.08 * min(height, width)
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for _ in range(n_fake):
        a, b = med * rng.uniform(0.25, 0.6), med * rng.uniform(0.15, 0.45)
        cx, cy = rng.uniform(a, max(width - a, a + 1)), rng.uniform(a, max(height - a, a + 1))
        th = rng.uniform(0, np.pi)
        x = cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
        y = cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
        q = np.stack([np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)], axis=1)
        out.append(q.astype(np.float32))
    conf = rng.uniform(0.3, 0.97, size=len(out)).astype(np.float32)
    return out, conf


# ----------------------------------------------------------------------------------------------- drawing
_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def font(size: int) -> ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        try:
            _FONT_CACHE[size] = ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow without FreeType default font
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def _blend(img: np.ndarray, mask: np.ndarray, rgb: tuple[int, int, int], alpha: float) -> None:
    if mask.any():
        img[mask] = (img[mask].astype(np.float32) * (1 - alpha) + np.array(rgb, np.float32) * alpha).astype(
            np.uint8
        )


def _contours(img: np.ndarray, masks: np.ndarray, rgb: tuple[int, int, int], thickness: int) -> None:
    for m in masks:
        if not m.any():
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, rgb, thickness, lineType=cv2.LINE_AA)


def _resize_masks(masks: np.ndarray, h: int, w: int) -> np.ndarray:
    if masks.shape[1:] == (h, w):
        return masks
    out = np.zeros((len(masks), h, w), dtype=bool)
    for i, m in enumerate(masks):
        out[i] = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return out


def display_size(h: int, w: int, min_h: int = 360, max_h: int = 720) -> tuple[int, int]:
    th = int(min(max(h, min_h), max_h))
    return th, max(1, int(round(w * th / h)))


def _wrap(
    draw: ImageDraw.ImageDraw, parts: Sequence[str], fnt, max_w: int, sep: str = "   |   "
) -> list[str]:
    lines: list[str] = []
    cur = ""
    for p in parts:
        cand = p if not cur else cur + sep + p
        if cur and draw.textlength(cand, font=fnt) > max_w:
            lines.append(cur)
            cur = p
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _fmt(x: float, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def make_tiles(
    img_rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray, matches: Sequence[tuple[int, int, float]]
) -> tuple[list[np.ndarray], np.ndarray]:
    """The 4 display-size tiles (Original, GT, Prediction, Comparison) + the display-size prediction masks."""
    h, w = img_rgb.shape[:2]
    assert gt.shape[1:] == (h, w) and pred.shape[1:] == (h, w), "mask size must equal the image size"
    th, tw = display_size(h, w)
    base = cv2.resize(img_rgb, (tw, th), interpolation=cv2.INTER_AREA if th < h else cv2.INTER_LINEAR)
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    g = _resize_masks(gt, th, tw)
    p = _resize_masks(pred, th, tw)
    line_w = max(1, round(th / 300))

    t_orig = base.copy()

    t_gt = base.copy()
    ug = g.any(axis=0) if len(g) else np.zeros((th, tw), bool)
    _blend(t_gt, ug, GT_RGB, 0.45)
    _contours(t_gt, g, GT_RGB, line_w + 1)

    t_pred = base.copy()
    up = p.any(axis=0) if len(p) else np.zeros((th, tw), bool)
    _blend(t_pred, up, PRED_RGB, 0.45)
    _contours(t_pred, p, PRED_RGB, line_w + 1)

    gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    t_cmp = (np.stack([gray] * 3, axis=-1).astype(np.float32) * 0.55).astype(np.uint8)
    _blend(t_cmp, ug & up, OVERLAP_RGB, CMP_ALPHA)
    _blend(t_cmp, ug & ~up, MISSED_RGB, CMP_ALPHA)
    _blend(t_cmp, up & ~ug, EXTRA_RGB, CMP_ALPHA)
    mg = {a for a, _, _ in matches}
    mp = {b for _, b, _ in matches}
    fn_idx = [i for i in range(len(g)) if i not in mg]
    fp_idx = [j for j in range(len(p)) if j not in mp]
    if fn_idx:
        _contours(t_cmp, g[fn_idx], FN_OUTLINE_RGB, line_w + 1)
    if fp_idx:
        _contours(t_cmp, p[fp_idx], FP_OUTLINE_RGB, line_w + 1)
    return [t_orig, t_gt, t_pred, t_cmp], p


def render_panel(
    img_rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    matches: Sequence[tuple[int, int, float]],
    metrics: dict,
    title: str,
    historical: bool = False,
    pred_conf: np.ndarray | None = None,
    show_conf: bool = False,
    subtitle: str = "",
) -> np.ndarray:
    """4 tiles side by side: Original | GT | Prediction | Comparison, with a header and a legend. RGB uint8."""
    tiles, p = make_tiles(img_rgb, gt, pred, matches)
    th, tw = tiles[0].shape[:2]

    gap = max(4, tw // 120)
    fs = int(min(max(round(th / 18), 16), 30))
    f_big, f_small = font(fs + 2), font(fs)
    width = 4 * tw + 3 * gap
    canvas_probe = ImageDraw.Draw(Image.new("RGB", (8, 8)))

    m = metrics
    stats = [
        f"pixel IoU {_fmt(m['pixel_iou'])}",
        f"Dice {_fmt(m['dice'])}",
        f"GT {m['n_gt']}  pred {m['n_pred']}",
        f"TP {m['tp']}  FP {m['fp']}  FN {m['fn']}  (IoU>=0.5)",
        f"P {_fmt(m['precision'], 2)}  R {_fmt(m['recall'], 2)}  F1 {_fmt(m['f1'], 2)}",
        f"matched mIoU {_fmt(m['matched_mean_iou'], 2)}",
    ]
    head_lines = [(title, f_big, HIST_FG if historical else HEADER_FG)]
    if historical:
        head_lines.append(("HISTORICAL MODEL - likely train/val leak, not comparable", f_small, HIST_FG))
    if subtitle:
        head_lines.append((subtitle, f_small, (190, 190, 190)))
    head_lines += [(s, f_small, HEADER_FG) for s in _wrap(canvas_probe, stats, f_small, width - 2 * gap)]
    pad = fs // 2
    lh_big, lh_small = int(fs * 1.45) + 2, int(fs * 1.35)
    head_h = pad * 2 + sum(lh_big if f is f_big else lh_small for _, f, _ in head_lines)
    cap_h = int(fs * 1.6)

    legend = [
        (GT_RGB, "GT"),
        (PRED_RGB, "prediction"),
        (OVERLAP_RGB, "overlap (GT & pred)"),
        (MISSED_RGB, "missed (GT only)"),
        (EXTRA_RGB, "extra (pred only)"),
        (None, "outline in comparison = unmatched instance (FN light red / FP light magenta)"),
    ]
    sw = fs
    items_w = [sw + 8 + int(canvas_probe.textlength(t, font=f_small)) + 2 * fs for _, t in legend]
    rows: list[list[int]] = [[]]
    cur = gap
    for i, iw in enumerate(items_w):
        if rows[-1] and cur + iw > width - gap:
            rows.append([])
            cur = gap
        rows[-1].append(i)
        cur += iw
    leg_h = pad + len(rows) * lh_small + pad

    H = head_h + cap_h + th + leg_h
    panel = Image.new("RGB", (width, H), HEADER_BG)
    for i, t in enumerate(tiles):
        panel.paste(Image.fromarray(t), (i * (tw + gap), head_h + cap_h))
    d = ImageDraw.Draw(panel)
    y = pad
    for text, f, col in head_lines:
        d.text((gap, y), text, font=f, fill=col)
        y += lh_big if f is f_big else lh_small
    caps = ["Original", f"Ground truth (n={m['n_gt']})", f"Prediction (n={m['n_pred']})", "Comparison"]
    for i, c in enumerate(caps):
        cw = d.textlength(c, font=f_small)
        d.text(
            (i * (tw + gap) + (tw - cw) / 2, head_h + (cap_h - fs) / 2 - 2), c, font=f_small, fill=HEADER_FG
        )

    if show_conf and pred_conf is not None and len(pred_conf) == len(p) <= MAX_CONF_LABELS:
        fc = font(max(11, fs - 6))
        x_off = 2 * (tw + gap)
        for j, mm in enumerate(p):
            ys = np.flatnonzero(mm.any(axis=1))
            if ys.size == 0:
                continue
            xs = np.flatnonzero(mm.any(axis=0))
            tx, ty = x_off + int(xs[0]), head_h + cap_h + max(int(ys[0]) - fs + 4, 0)
            d.text(
                (tx, ty),
                f"{float(pred_conf[j]):.2f}",
                font=fc,
                fill=(255, 255, 255),
                stroke_width=2,
                stroke_fill=(0, 0, 0),
            )

    y = head_h + cap_h + th + pad
    for r in rows:
        x = gap
        for i in r:
            col, text = legend[i]
            if col is not None:
                d.rectangle([x, y + 2, x + sw, y + 2 + sw - 4], fill=col, outline=(255, 255, 255))
                tx = x + sw + 8
            else:
                tx = x
            d.text((tx, y), text, font=f_small, fill=HEADER_FG)
            x += items_w[i]
        y += lh_small
    return np.asarray(panel)


def contact_sheet(
    panels: Sequence[np.ndarray], title: str, cols: int = 2, thumb_w: int = 1200, historical: bool = False
) -> np.ndarray:
    """Grid of downscaled panels with a title band. RGB uint8."""
    if not panels:
        panels = [np.full((60, thumb_w, 3), 40, np.uint8)]
    thumbs = []
    for pnl in panels:
        h, w = pnl.shape[:2]
        tw = min(thumb_w, w)
        thumbs.append(cv2.resize(pnl, (tw, max(1, round(h * tw / w))), interpolation=cv2.INTER_AREA))
    cell_w = max(t.shape[1] for t in thumbs)
    cell_h = max(t.shape[0] for t in thumbs)
    cols = max(1, min(cols, len(thumbs)))
    n_rows = math.ceil(len(thumbs) / cols)
    gap = 8
    fs = 28
    title_h = fs * 2 + 16
    W = cols * cell_w + (cols + 1) * gap
    H = title_h + n_rows * (cell_h + gap) + gap
    sheet = Image.new("RGB", (W, H), (12, 12, 14))
    d = ImageDraw.Draw(sheet)
    d.text((gap, 10), title, font=font(fs), fill=HIST_FG if historical else HEADER_FG)
    for k, t in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet.paste(Image.fromarray(t), (gap + c * (cell_w + gap), title_h + r * (cell_h + gap)))
    return np.asarray(sheet)


def save_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, optimize=False, compress_level=6)


# ----------------------------------------------------------------------------------------------- html
def safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", label) or "model"


def render_html(
    title: str,
    models: Sequence[dict],
    summaries: dict[str, dict],
    panels: dict[str, list[dict]],
    notes: Sequence[str] = (),
) -> str:
    """Self-contained local gallery: relative links only, no scripts, no external resources."""
    e = html.escape
    out = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{e(title)}</title><style>",
        "body{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#16161a;color:#eee;margin:16px}",
        "a{color:#9cf}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #444;padding:3px 8px;"
        "text-align:right}th{background:#2a2a30}td.l,th.l{text-align:left}.hist{color:#ffaa3c;font-weight:bold}",
        "figure{margin:10px 0 18px 0}figure img{max-width:100%;border:1px solid #333}"
        "figcaption{font-size:13px;color:#bbb}",
        "</style></head><body>",
        f"<h1>{e(title)}</h1>",
    ]
    for n in notes:
        out.append(f"<p>{e(n)}</p>")
    cols = [
        ("n img", "n_images"),
        ("pixel IoU", "pixel_iou"),
        ("Dice", "dice"),
        ("P@.5", "precision"),
        ("R@.5", "recall"),
        ("F1@.5", "f1"),
        ("R small", "small"),
        ("R med", "medium"),
        ("R large", "large"),
    ]
    out.append(
        "<h2>Aggregate (pixel IoU / Dice: mean over images; P/R/F1 and bucket recall: micro)</h2><table><tr>"
    )
    out.append("<th class='l'>model</th>" + "".join(f"<th>{e(c)}</th>" for c, _ in cols) + "</tr>")
    for md in models:
        lab = md["label"]
        s = summaries.get(lab)
        if not s:
            continue
        vals = [
            str(s["n_images"]),
            _fmt(s["means"]["pixel_iou"]),
            _fmt(s["means"]["dice"]),
            _fmt(s["micro"]["precision"]),
            _fmt(s["micro"]["recall"]),
            _fmt(s["micro"]["f1"]),
        ] + [_fmt(s["buckets"][b]["recall"]) for b in BUCKETS]
        hist = " <span class='hist'>[historical / likely leak]</span>" if md.get("historical") else ""
        out.append(
            f"<tr><td class='l'><a href='#m-{e(safe_label(lab))}'>{e(lab)}</a>{hist}</td>"
            + "".join(f"<td>{v}</td>" for v in vals)
            + "</tr>"
        )
    out.append("</table>")
    for md in models:
        lab = md["label"]
        sl = safe_label(lab)
        hist = " <span class='hist'>HISTORICAL / likely leak</span>" if md.get("historical") else ""
        out.append(f"<h2 id='m-{e(sl)}'>{e(lab)}{hist}</h2>")
        meta = ", ".join(
            f"{k}={md[k]}"
            for k in ("method", "repeat", "imgsz", "val_mask_map50_95")
            if md.get(k) is not None
        )
        if meta:
            out.append(f"<p>{e(meta)}</p>")
        if panels.get(lab):
            out.append(f"<p><a href='contact_{e(sl)}.png'>contact sheet</a></p>")
        for pnl in panels.get(lab, []):
            out.append(
                f"<figure><a href='{e(pnl['href'])}'><img loading='lazy' src='{e(pnl['href'])}' alt=''></a>"
                f"<figcaption>{e(pnl['caption'])}</figcaption></figure>"
            )
    out.append("</body></html>")
    doc = "\n".join(out)
    assert "http://" not in doc and "https://" not in doc and "<script" not in doc.lower()
    return doc


def table_lines(rows: Sequence[tuple[str, dict, bool]]) -> list[str]:
    """Plain-text aggregate table: (label, summary, historical)."""
    hdr = f"{'model':<24} {'n':>4} {'pixIoU':>7} {'Dice':>6} {'P@.5':>6} {'R@.5':>6} {'F1@.5':>6} {'R_sm':>6} {'R_md':>6} {'R_lg':>6} {'merg':>5}"
    lines = [hdr, "-" * len(hdr)]
    for lab, s, hist in rows:
        b = s["buckets"]
        lines.append(
            f"{(lab + (' [HIST]' if hist else ''))[:24]:<24} {s['n_images']:>4} {_fmt(s['means']['pixel_iou']):>7} "
            f"{_fmt(s['means']['dice']):>6} {_fmt(s['micro']['precision']):>6} {_fmt(s['micro']['recall']):>6} "
            f"{_fmt(s['micro']['f1']):>6} {_fmt(b['small']['recall']):>6} {_fmt(b['medium']['recall']):>6} "
            f"{_fmt(b['large']['recall']):>6} {_fmt(s['means']['n_merged_pred'], 2):>5}"
        )
    return lines


ProgressFn = Callable[[str], None]
