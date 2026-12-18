"""BBBC038v1 (2018 Data Science Bowl, stage 1 nuclei) -> Ultralytics YOLO-seg dataset with a leakage-aware split.

WHY this module exists: the main experiment uses the private cilia frames of the previous study; BBBC038v1 is a
public CC0 instance-segmentation benchmark (https://bbbc.broadinstitute.org/BBBC038) used as the backup dataset,
for development/timing rehearsals and for the viva demo (no patient images on screen). Three properties of the
data drive the design:

1. Labels are one binary PNG per nucleus (stage1_train) or Kaggle run-length encodings (stage1_test, column-major,
   1-indexed). Ultralytics wants one polygon per instance, so every mask goes through ``cv2.findContours`` and the
   conversion is *measured* (raster IoU of the written label line vs. the source mask) instead of assumed.
2. Many training images are 2x2 (some 4x4) tiles of one larger acquisition, and a few are near-duplicates. A
   random image-level split would put neighbouring tiles into train and val, inflating validation scores and -
   worse for this project - rewarding search methods that overfit val. Tiles are re-connected by matching the
   pixel lines where they touch, near-duplicates by perceptual hash verified with thumbnail correlation, and the
   resulting union-find groups are split as units.
3. ``metadata.xlsx`` only has per-source-collection aggregates (no image ids), so it cannot provide groups; the
   modality strata therefore come from a simple deterministic image rule, and the metadata is used to
   cross-check the image-size counts.

The split never looks at the test set. Test/train overlap is only *reported* - the decision is the authors'.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import shutil
import stat
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree as ET

import cv2
import imagehash
import numpy as np
import yaml
from PIL import Image

BBBC038_URL = "https://data.broadinstitute.org/bbbc/BBBC038/"
# Published/pinned digests. metadata.xlsx has no pinned digest: it is informational only and its observed sha256
# is recorded in the summary instead of being enforced.
DOWNLOADS: dict[str, str | None] = {
    "stage1_train.zip": "dcb6edc2690f137406638b2309581a71522c4dff19157d118453b448dcddcb68",
    "stage1_test.zip": "c097954151884341448a5c77aab21f581815ad9cad203ff2ff38d6947c9f0733",
    "stage1_solution.csv": "b697d9ae093d72079f45adea7e9823204d3f67dd5ab657f68ce86ab988fc32f9",
    "metadata.xlsx": None,
}
EXTRACT_TO = {"stage1_train.zip": "stage1_train", "stage1_test.zip": "stage1_test"}
SPLITS = ("train", "val", "test")
CLASS_NAMES = {0: "nucleus"}
MODALITIES = ("fluorescence", "brightfield", "histology")
SPLIT_VERSION = "bbbc038_split_v1"
CSV_HEADER = ("image_id", "group_id", "modality", "split")


class DataError(RuntimeError):
    """Input data does not look like BBBC038 stage 1 (or an output path is unsafe)."""


class DownloadError(RuntimeError):
    """A file could not be downloaded or failed its sha256 check."""


# --------------------------------------------------------------------------------------------- run-length coding
def rle_decode(rle: str, height: int, width: int) -> np.ndarray:
    """Decode a Kaggle DSB-2018 run-length string into a bool mask of shape (height, width).

    Pixel numbers are 1-indexed and run top-to-bottom, then left-to-right (column-major). This was verified on the
    real stage1_solution.csv: column-major decoding gives one connected blob per row lying on bright nuclei, while
    row-major decoding gives fragmented stripes with no intensity contrast.
    """
    vals = np.asarray(rle.split(), dtype=np.int64)
    if vals.size == 0 or vals.size % 2:
        raise ValueError("run-length string must contain (start, length) pairs")
    starts, lengths = vals[0::2] - 1, vals[1::2]
    total = height * width
    if (starts < 0).any() or (lengths <= 0).any() or (starts + lengths > total).any():
        raise ValueError("run-length string addresses pixels outside the image")
    flat = np.zeros(total, dtype=bool)
    for start, length in zip(starts.tolist(), lengths.tolist(), strict=True):
        flat[start : start + length] = True
    return flat.reshape(width, height).T


def rle_encode(mask: np.ndarray) -> str:
    """Inverse of :func:`rle_decode` (column-major, 1-indexed). Used by tests and for synthetic fixtures."""
    flat = np.asarray(mask, dtype=bool).ravel(order="F").astype(np.int8)
    padded = np.concatenate([[0], flat, [0]])
    runs = np.flatnonzero(padded[1:] != padded[:-1]) + 1
    runs[1::2] -= runs[0::2]
    return " ".join(str(int(v)) for v in runs)


# ------------------------------------------------------------------------------------------- mask <-> polygon
@dataclass(frozen=True)
class PolygonResult:
    """Outcome of converting one instance mask. ``points`` is None for degenerate masks (< 3 contour points)."""

    points: np.ndarray | None  # (N, 2) int32 pixel indices (x, y) in full-image coordinates
    n_components: int  # 8-connected components in the source mask
    pixels_lost: int  # foreground pixels outside the kept (largest) component
    bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 (exclusive) of the source mask


def _largest_contour(mask: np.ndarray, method: int) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, method)
    if not contours:
        return None
    return max(contours, key=len).reshape(-1, 2)


def mask_to_polygon(mask: np.ndarray, simplify_eps: float = 0.0) -> PolygonResult:
    """Outer contour of the largest 8-connected component of ``mask``.

    WHY these choices: Ultralytics stores one polygon per instance, so (a) a mask with several pieces keeps its
    largest piece (the loss is counted, it is tiny on BBBC038), (b) RETR_EXTERNAL fills holes, which in nuclei
    masks are annotation artefacts, and (c) CHAIN_APPROX_SIMPLE only drops collinear points, so it is lossless
    after rasterisation; it falls back to CHAIN_APPROX_NONE for 1-px-wide shapes that SIMPLE collapses to two
    points. ``simplify_eps`` > 0 adds Douglas-Peucker simplification; it is off by default because it costs
    ~1 % mean IoU at 0.5 px on these small objects and Ultralytics resamples every polygon to a fixed number of
    points anyway, so fewer points buy nothing during training.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return PolygonResult(None, 0, 0, None)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = np.ascontiguousarray(m[y0:y1, x0:x1])
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    n_components = n_labels - 1
    pixels_lost = 0
    if n_components > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = (labels == keep).astype(np.uint8)
        pixels_lost = int(crop.sum()) - int(comp.sum())
    else:
        comp = crop
    pts = _largest_contour(comp, cv2.CHAIN_APPROX_SIMPLE)
    if pts is None or len(pts) < 3:
        pts = _largest_contour(comp, cv2.CHAIN_APPROX_NONE)
    if pts is None or len(pts) < 3:
        return PolygonResult(None, n_components, pixels_lost, (x0, y0, x1, y1))
    if simplify_eps > 0:
        simplified = cv2.approxPolyDP(pts.reshape(-1, 1, 2), simplify_eps, True).reshape(-1, 2)
        if len(simplified) >= 3:
            pts = simplified
    pts = (pts + np.array([x0, y0])).astype(np.int32)
    return PolygonResult(pts, n_components, pixels_lost, (x0, y0, x1, y1))


def polygon_to_label_line(points: np.ndarray, width: int, height: int, cls: int = 0) -> str:
    """YOLO-seg line ``cls x1 y1 x2 y2 ...`` normalised to [0, 1].

    WHY +0.5: contour points are pixel *indices*; the pixel centre in continuous image coordinates (the COCO
    convention Ultralytics' pretrained weights were trained with) is index + 0.5. It also makes the round trip
    exact: Ultralytics rasterises with ``int32`` truncation, and floor((i + 0.5) / W * W) == i even after
    6-decimal rounding, whereas i / W can round to just below i and shift the polygon by one pixel.
    """
    xy = (np.asarray(points, dtype=np.float64) + 0.5) / np.array([width, height], dtype=np.float64)
    xy = np.clip(xy, 0.0, 1.0)
    return f"{cls} " + " ".join(f"{v:.6f}" for v in xy.ravel())


def parse_label_line(line: str, width: int, height: int) -> tuple[int, np.ndarray]:
    """(class, int32 pixel points) the way Ultralytics turns a label line back into pixels (truncation)."""
    tokens = line.split()
    if len(tokens) < 7 or len(tokens) % 2 == 0:
        raise ValueError("a polygon line needs a class and at least 3 (x, y) points")
    xy = np.asarray(tokens[1:], dtype=np.float64).reshape(-1, 2)
    pts = np.floor(xy * np.array([width, height], dtype=np.float64)).astype(np.int32)
    return int(tokens[0]), pts


def rasterize_label_line(line: str, width: int, height: int) -> np.ndarray:
    """Bool mask (height, width) of one label line, filled like Ultralytics' ``polygon2mask`` at native size."""
    _, pts = parse_label_line(line, width, height)
    canvas = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(canvas, [pts.reshape(-1, 1, 2)], 1)
    return canvas.astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 1.0


@dataclass(frozen=True)
class InstanceRecord:
    """Fidelity of one converted instance; ``line`` is None if the mask was degenerate and skipped."""

    line: str | None
    iou: float
    n_points: int
    n_components: int
    pixels_lost: int
    pixels_added: int  # raster pixels not in the source mask (filled holes, simplification)
    area: int
    polygon_area: float  # shoelace area through pixel centres (shows the half-pixel boundary effect)


def convert_instance(mask: np.ndarray, width: int, height: int, simplify_eps: float = 0.0) -> InstanceRecord:
    """Mask -> label line, plus a round-trip check through the *written text* (what Ultralytics will read)."""
    m = np.asarray(mask) > 0
    poly = mask_to_polygon(m, simplify_eps)
    area = int(m.sum())
    if poly.points is None or poly.bbox is None:
        return InstanceRecord(None, 0.0, 0, poly.n_components, poly.pixels_lost, 0, area, 0.0)
    line = polygon_to_label_line(poly.points, width, height)
    x0, y0, x1, y1 = poly.bbox
    _, pts = parse_label_line(line, width, height)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(canvas, [(pts - np.array([x0, y0], dtype=np.int32)).reshape(-1, 1, 2)], 1)
    raster, src = canvas.astype(bool), m[y0:y1, x0:x1]
    return InstanceRecord(
        line=line,
        iou=mask_iou(raster, src),
        n_points=len(pts),
        n_components=poly.n_components,
        pixels_lost=poly.pixels_lost,
        pixels_added=int((raster & ~src).sum()),
        area=area,
        polygon_area=float(cv2.contourArea(poly.points.astype(np.float32))),
    )


# ------------------------------------------------------------------------------------------------ images
@dataclass
class ImageInfo:
    image_id: str
    width: int
    height: int
    modality: str
    gray: np.ndarray = field(repr=False)  # uint8 (height, width), kept for hashing / border matching
    alpha_not_opaque: bool = False


def load_rgb(path: Path) -> tuple[np.ndarray, bool]:
    """uint8 RGB array; alpha is dropped (it is fully opaque in BBBC038) but reported if it is not."""
    with Image.open(path) as im:
        im.load()
        alpha_not_opaque = False
        if im.mode in ("RGBA", "LA", "PA"):
            alpha_not_opaque = bool(np.asarray(im.getchannel("A")).min() < 255)
        if im.mode not in ("1", "L", "LA", "P", "PA", "RGB", "RGBA"):
            raise DataError(f"unsupported image mode {im.mode} in {path.name}")
        rgb = np.asarray(im.convert("RGB"))
    return rgb, alpha_not_opaque


def classify_modality(rgb: np.ndarray) -> str:
    """Deterministic image-type rule, needed because metadata.xlsx has no per-image rows.

    Colour (stained tissue) -> ``histology``; grayscale with a bright background -> ``brightfield``; grayscale
    with a dark background -> ``fluorescence``. On BBBC038 the three classes are cleanly separated (chroma is
    exactly 0 or > 25, medians are < 50 or > 150), so the thresholds are not delicate.
    """
    a = np.asarray(rgb, dtype=np.int16)
    chroma = float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean())
    if chroma > 3.0:
        return "histology"
    return "brightfield" if float(np.median(a.mean(axis=2))) > 127 else "fluorescence"


def image_info(image_id: str, path: Path) -> ImageInfo:
    rgb, alpha_not_opaque = load_rgb(path)
    gray = np.asarray(Image.fromarray(rgb).convert("L"))
    return ImageInfo(image_id, rgb.shape[1], rgb.shape[0], classify_modality(rgb), gray, alpha_not_opaque)


def scan_ids(split_dir: Path) -> list[str]:
    """Image ids of a stage1 folder (``<id>/images/<id>.png``); anything else is an error, not a silent skip."""
    if not split_dir.is_dir():
        raise DataError(f"missing folder {split_dir.name}")
    ids = sorted(p.name for p in split_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    missing = [i for i in ids if not (split_dir / i / "images" / f"{i}.png").is_file()]
    if missing:
        raise DataError(f"{len(missing)} folders in {split_dir.name} have no images/<id>.png")
    if not ids:
        raise DataError(f"no images in {split_dir.name}")
    return ids


# --------------------------------------------------------------------------------- near-duplicates & tiles
@dataclass(frozen=True)
class DupParams:
    """Near-duplicate rule. phash alone is unreliable on dark fluorescence images (an unrelated BBBC038 pair has
    phash distance 10 but thumbnail correlation 0.08), so a hash hit must be confirmed by the correlation of
    32x32 thumbnails, which is also invariant to the gain changes seen between stage1_test and stage1_train."""

    phash_max: int = 10
    thumb_corr_min: float = 0.90
    thumb_corr_alone: float = 0.95
    thumb_size: int = 32


@dataclass(frozen=True)
class EdgeParams:
    """Tile-adjacency rule: image A's last column (row) is compared with image B's first column (row).

    The lines are high-passed (minus a 31-px moving average) so vignetting and background level do not create
    correlation; a match must also have a cross-image line difference no larger than ``max_mad_ratio`` times the
    difference between two neighbouring lines inside each image (true neighbours are just one more line apart).
    Strict tier: corr >= 0.90 with clear detail on both lines. Mutual tier: weaker correlation is accepted only
    if A and B are each other's best match. On BBBC038 this re-assembles complete 2x2 and 4x4 mosaics with zero
    layout conflicts; looser settings start chaining unrelated dark tiles into 30+ image groups.
    """

    strict_corr: float = 0.90
    strict_min_detail: float = 2.0
    mutual_corr: float = 0.75
    mutual_min_detail: float = 1.0
    max_mad_ratio: float = 1.5
    highpass_window: int = 31


@dataclass(frozen=True)
class DupPair:
    a: str
    b: str
    phash_distance: int
    thumb_corr: float


@dataclass(frozen=True)
class TileEdge:
    """``a`` is left of ``b`` (orient "h") or above ``b`` (orient "v")."""

    a: str
    b: str
    orient: str
    corr: float
    tier: str


@dataclass(frozen=True)
class Fingerprints:
    ids: list[str]
    phash: np.ndarray  # (n, 64) bool
    thumbs: np.ndarray  # (n, t*t) zero-mean unit-norm float64


def fingerprints(gray: Mapping[str, np.ndarray], params: DupParams | None = None) -> Fingerprints:
    params = params or DupParams()
    ids = sorted(gray)
    hashes, thumbs = [], []
    for i in ids:
        im = Image.fromarray(np.asarray(gray[i], dtype=np.uint8))
        hashes.append(np.asarray(imagehash.phash(im).hash, dtype=bool).ravel())
        t = np.asarray(
            im.resize((params.thumb_size, params.thumb_size), Image.BILINEAR), dtype=np.float64
        ).ravel()
        t -= t.mean()
        norm = float(np.linalg.norm(t))
        thumbs.append(t / norm if norm > 0 else t)
    size = params.thumb_size * params.thumb_size
    return Fingerprints(
        ids,
        np.array(hashes, dtype=bool).reshape(len(ids), 64),
        np.array(thumbs, dtype=np.float64).reshape(len(ids), size),
    )


def near_duplicate_pairs(
    fa: Fingerprints, fb: Fingerprints | None = None, params: DupParams | None = None
) -> tuple[list[DupPair], int]:
    """Verified near-duplicate pairs within ``fa`` (fb None) or between ``fa`` and ``fb``.

    Also returns the number of phash-only candidates (distance <= phash_max) so the effect of the verification
    step is visible in the summary.
    """
    params = params or DupParams()
    other = fa if fb is None else fb
    dist = (fa.phash[:, None, :] != other.phash[None, :, :]).sum(-1)
    corr = fa.thumbs @ other.thumbs.T
    hit = ((dist <= params.phash_max) & (corr >= params.thumb_corr_min)) | (corr >= params.thumb_corr_alone)
    cand = dist <= params.phash_max
    if fb is None:
        upper = np.triu(np.ones_like(hit, dtype=bool), k=1)
        hit, cand = hit & upper, cand & upper
    pairs = [
        DupPair(fa.ids[i], other.ids[j], int(dist[i, j]), round(float(corr[i, j]), 4))
        for i, j in zip(*np.nonzero(hit), strict=True)
    ]
    return pairs, int(cand.sum())


def _highpass(v: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    padded = np.pad(v, pad, mode="edge")
    csum = np.concatenate([[0.0], np.cumsum(padded, dtype=np.float64)])
    return v - (csum[window:] - csum[:-window]) / window


def _zscore(v: np.ndarray) -> np.ndarray:
    sd = float(v.std())
    return (v - v.mean()) / sd if sd > 1e-9 else np.zeros_like(v)


def _border_line(g: np.ndarray, orient: str, idx: int) -> np.ndarray:
    return (g[:, idx] if orient == "h" else g[idx, :]).astype(np.float64)


def find_tile_neighbours(gray: Mapping[str, np.ndarray], params: EdgeParams | None = None) -> list[TileEdge]:
    """All tile-adjacency edges among ``gray`` images (see :class:`EdgeParams` for the rule and WHY)."""
    params = params or EdgeParams()
    ids = sorted(gray)
    edges: list[TileEdge] = []
    for orient in ("h", "v"):
        by_len: dict[int, list[str]] = defaultdict(list)
        for i in ids:
            g = gray[i]
            if g.shape[0] >= 2 and g.shape[1] >= 2:
                by_len[g.shape[0] if orient == "h" else g.shape[1]].append(i)
        for length, ks in sorted(by_len.items()):
            if len(ks) < 2:
                continue
            last = np.stack([_border_line(gray[k], orient, -1) for k in ks])
            last2 = np.stack([_border_line(gray[k], orient, -2) for k in ks])
            first = np.stack([_border_line(gray[k], orient, 0) for k in ks])
            first2 = np.stack([_border_line(gray[k], orient, 1) for k in ks])
            hp_last = np.stack([_highpass(v, params.highpass_window) for v in last])
            hp_first = np.stack([_highpass(v, params.highpass_window) for v in first])
            corr = (
                np.stack([_zscore(v) for v in hp_last]) @ np.stack([_zscore(v) for v in hp_first]).T / length
            )
            np.fill_diagonal(corr, -1.0)
            detail_last, detail_first = hp_last.std(axis=1), hp_first.std(axis=1)
            self_last = np.abs(last - last2).mean(axis=1)
            self_first = np.abs(first - first2).mean(axis=1)
            best_right, best_left = corr.argmax(axis=1), corr.argmax(axis=0)
            floor = min(params.strict_corr, params.mutual_corr)
            for i, j in zip(*np.nonzero(corr >= floor), strict=True):
                c = float(corr[i, j])
                mad = float(np.abs(last[i] - first[j]).mean())
                ratio_ok = mad <= params.max_mad_ratio * 0.5 * float(self_last[i] + self_first[j])
                detail = float(min(detail_last[i], detail_first[j]))
                if not ratio_ok:
                    continue
                if c >= params.strict_corr and detail >= params.strict_min_detail:
                    tier = "strict"
                elif (
                    c >= params.mutual_corr
                    and detail >= params.mutual_min_detail
                    and best_right[i] == j
                    and best_left[j] == i
                ):
                    tier = "mutual"
                else:
                    continue
                edges.append(TileEdge(ks[i], ks[j], orient, round(c, 4), tier))
    return edges


def layout_diagnostics(edges: Sequence[TileEdge]) -> dict[str, int]:
    """Place each connected set of tiles on a grid; contradictions hint at false adjacency matches."""
    adj: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for e in edges:
        dx, dy = (1, 0) if e.orient == "h" else (0, 1)
        adj[e.a].append((e.b, dx, dy))
        adj[e.b].append((e.a, -dx, -dy))
    pos: dict[str, tuple[int, int]] = {}
    duplicates = 0
    for start in sorted(adj):
        if start in pos:
            continue
        component = {start: (0, 0)}
        stack = [start]
        while stack:
            u = stack.pop()
            for v, dx, dy in adj[u]:
                if v not in component:
                    component[v] = (component[u][0] + dx, component[u][1] + dy)
                    stack.append(v)
        duplicates += sum(c - 1 for c in Counter(component.values()).values() if c > 1)
        pos.update(component)
    conflicts = 0
    for e in edges:
        dx, dy = (1, 0) if e.orient == "h" else (0, 1)
        conflicts += (pos[e.a][0] + dx, pos[e.a][1] + dy) != pos[e.b]
    return {"layout_conflicts": conflicts, "tiles_sharing_a_grid_position": duplicates}


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo


def group_images(ids: Iterable[str], pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Union-find over linked pairs; group ids g000.. are numbered by each group's smallest image id."""
    uf = UnionFind(ids)
    for a, b in pairs:
        uf.union(a, b)
    roots = sorted({uf.find(i) for i in uf.parent})
    names = {r: f"g{n:03d}" for n, r in enumerate(roots)}
    return {i: names[uf.find(i)] for i in uf.parent}


def split_groups(
    group_of: Mapping[str, str], stratum_of: Mapping[str, str], val_frac: float, seed: int
) -> dict[str, str]:
    """Stratified group split: each stratum's val share approaches ``val_frac`` without breaking a group.

    Groups are visited in a seeded random order (sizes are deliberately *not* sorted, so val is not biased towards
    the big mosaics) and go to val while that keeps the stratum at most half an image above its target.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    members: dict[str, list[str]] = defaultdict(list)
    for img in sorted(group_of):
        members[group_of[img]].append(img)
    g_stratum = {
        g: sorted(Counter(stratum_of[i] for i in imgs).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for g, imgs in members.items()
    }
    target: Counter[str] = Counter()
    for g, imgs in members.items():
        target[g_stratum[g]] += len(imgs)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    taken: Counter[str] = Counter()
    split: dict[str, str] = {}
    for g in order:
        s, n = g_stratum[g], len(members[g])
        to_val = taken[s] + n <= val_frac * target[s] + 0.5
        if to_val:
            taken[s] += n
        for img in members[g]:
            split[img] = "val" if to_val else "train"
    return split


# ------------------------------------------------------------------------------------------------ metadata
_XNS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_RNS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def _col_index(ref: str) -> int:
    n = 0
    for ch in ref:
        if not ch.isalpha():
            break
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def read_xlsx(path: Path, max_part_bytes: int = 20 * 1024 * 1024) -> dict[str, list[list[str]]]:
    """Minimal .xlsx reader (zipfile + ElementTree) so openpyxl is not a dependency. Values come back as text."""
    with zipfile.ZipFile(path) as zf:

        def part(name: str) -> bytes:
            info = zf.getinfo(name)
            if info.file_size > max_part_bytes:
                raise DataError(f"xlsx part {name} is unexpectedly large")
            return zf.read(info)

        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            for si in ET.fromstring(part("xl/sharedStrings.xml")).iter(f"{_XNS}si"):
                shared.append("".join(t.text or "" for t in si.iter(f"{_XNS}t")))
        rels = {r.get("Id"): r.get("Target", "") for r in ET.fromstring(part("xl/_rels/workbook.xml.rels"))}
        sheets: dict[str, list[list[str]]] = {}
        for sheet in ET.fromstring(part("xl/workbook.xml")).iter(f"{_XNS}sheet"):
            target = rels.get(sheet.get(f"{_RNS}id"), "").lstrip("/")
            target = target if target.startswith("xl/") else f"xl/{target}"
            rows: list[list[str]] = []
            for row in ET.fromstring(part(target)).iter(f"{_XNS}row"):
                cells: dict[int, str] = {}
                for c in row.iter(f"{_XNS}c"):
                    v = c.find(f"{_XNS}v")
                    if c.get("t") == "s" and v is not None and v.text is not None:
                        val = shared[int(v.text)]
                    elif c.get("t") == "inlineStr":
                        val = "".join(t.text or "" for t in c.iter(f"{_XNS}t"))
                    else:
                        val = v.text if v is not None and v.text is not None else ""
                    cells[_col_index(c.get("r", "A"))] = val
                if any(x.strip() for x in cells.values()):
                    rows.append([cells.get(k, "") for k in range(max(cells) + 1)])
            sheets[sheet.get("name", target)] = rows
    return sheets


def _tiles_per_original(original: str, crop: str) -> int:
    try:
        (oh, ow), (ch, cw) = ([int(v) for v in x.lower().split("x")] for x in (original, crop))
    except ValueError:
        return 1
    return max(1, round((oh * ow) / (ch * cw)))


def metadata_summary(
    path: Path, observed_train_sizes_hw: Mapping[str, int], groups_by_size_hw: Mapping[str, int] | None = None
) -> dict[str, Any]:
    """What metadata.xlsx offers, and whether its per-collection training crop sizes match the images.

    WHY: the task asks to use metadata grouping if present. The file only has one row per source collection
    (no image ids), so it cannot group images; it can, however, confirm that the image-size classes used as
    strata correspond to the documented collections, and ``original_res / crop_size`` tells how many source
    acquisitions each size class should contain. More groups than expected sources means some tile relations
    were not detected (dark tiles without nuclei on the shared border) - a residual leakage risk to report.
    """
    groups_by_size_hw = groups_by_size_hw or {}
    sheets = read_xlsx(path)
    out: dict[str, Any] = {
        "sheets": {name: (rows[0] if rows else []) for name, rows in sheets.items()},
        "per_image_ids": False,
        "note": "one row per source collection (no image ids) - usable for cross-checks, not for grouping",
    }
    for rows in sheets.values():
        if not rows or not {"image_set", "crop_size", "num_images"} <= set(rows[0]):
            continue
        head = rows[0]
        names = ("image_set", "crop_size", "num_images", "project_id", "original_res")
        col = {name: head.index(name) if name in head else -1 for name in names}
        per_set: Counter[str] = Counter()
        expected: Counter[str] = Counter()
        sources: defaultdict[str, float] = defaultdict(float)
        collections_by_size: dict[str, list[str]] = defaultdict(list)
        for r in rows[1:]:
            r = r + [""] * (len(head) - len(r))
            try:
                n = int(float(r[col["num_images"]]))
            except ValueError:
                continue
            per_set[r[col["image_set"]]] += n
            if r[col["image_set"]] == "training":
                size = r[col["crop_size"]].replace(" ", "")
                expected[size] += n
                collections_by_size[size].append(r[col["project_id"]] if col["project_id"] >= 0 else "")
                original = r[col["original_res"]].replace(" ", "") if col["original_res"] >= 0 else size
                sources[size] += n / _tiles_per_original(original, size)
        out["num_images_by_image_set"] = dict(per_set)
        out["training_crop_size_check"] = {
            size: {
                "metadata": expected.get(size, 0),
                "observed": int(observed_train_sizes_hw.get(size, 0)),
                "collections": sorted(collections_by_size.get(size, [])),
                "source_images_implied": round(sources.get(size, 0.0), 1),
                "groups_found": int(groups_by_size_hw.get(size, 0)),
            }
            for size in sorted(set(expected) | set(observed_train_sizes_hw))
        }
        out["training_crop_sizes_match"] = all(
            v["metadata"] == v["observed"] for v in out["training_crop_size_check"].values()
        )
        break
    return out


# ------------------------------------------------------------------------------------- download & extract
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _content_range(value: str | None) -> tuple[int, int | None]:
    """(start, total) from ``bytes start-end/total``."""
    if not value or not value.startswith("bytes "):
        raise DownloadError("206 response without a usable Content-Range header")
    span, _, total = value[6:].partition("/")
    return int(span.split("-")[0]), (None if total in ("", "*") else int(total))


def download_file(
    url: str,
    dest: Path,
    sha256: str | None,
    *,
    client: Any = None,
    retries: int = 30,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> str:
    """Download with HTTP Range resume into ``dest.part``; verify sha256; then rename. Returns a status word.

    WHY: the BBBC server often drops long transfers. Each retry continues from the bytes already on disk;
    ``Accept-Encoding: identity`` keeps byte offsets meaningful. An existing ``dest`` with a wrong digest is
    left alone (never silently overwritten), a ``.part`` with a wrong digest is deleted.
    """
    import httpx  # local import: only needed for --download

    if dest.is_file():
        if sha256 is None or sha256_file(dest) == sha256:
            return "present"
        raise DownloadError(f"{dest.name} exists but its sha256 differs; move it away and retry")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    own_client = client is None
    if own_client:
        client = httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(60.0, connect=30.0),
            headers={"User-Agent": "bbbc038-prepare/1.0"},
        )
    total: int | None = None
    try:
        for attempt in range(1, retries + 1):
            pos = part.stat().st_size if part.exists() else 0
            if total is not None and pos >= total:
                break
            headers = {"Accept-Encoding": "identity"}
            if pos:
                headers["Range"] = f"bytes={pos}-"
            try:
                with client.stream("GET", url, headers=headers) as r:
                    if r.status_code == 416 and pos:
                        break  # nothing left to send: the .part is complete (the digest decides)
                    if r.status_code == 206:
                        start, total = _content_range(r.headers.get("content-range"))
                        if start != pos:
                            raise DownloadError("server resumed at an unexpected offset")
                        mode = "ab"
                    elif r.status_code == 200:
                        if pos:
                            log(f"  {dest.name}: server ignored the Range header, restarting")
                        length = r.headers.get("content-length")
                        total, mode = (int(length) if length else None), "wb"
                    else:
                        r.raise_for_status()
                        raise DownloadError(f"unexpected HTTP status {r.status_code}")
                    with part.open(mode) as f:
                        for block in r.iter_raw():  # unbuffered: every received byte survives a drop
                            f.write(block)
                size = part.stat().st_size
                if total is None or size >= total:
                    break
                log(f"  {dest.name}: connection closed at {size}/{total} bytes, resuming")
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                if code < 500 and code != 429:
                    raise DownloadError(f"{dest.name}: HTTP {code}") from e
                log(f"  {dest.name}: HTTP {code} (attempt {attempt}/{retries}), retrying")
                sleep(min(backoff_s * attempt, 30.0))
            except httpx.TransportError as e:
                log(f"  {dest.name}: {type(e).__name__} (attempt {attempt}/{retries}), resuming")
                sleep(min(backoff_s * attempt, 30.0))
        else:
            raise DownloadError(f"{dest.name}: giving up after {retries} attempts")
    finally:
        if own_client:
            client.close()
    digest = sha256_file(part)
    if sha256 is not None and digest != sha256:
        part.unlink()
        raise DownloadError(f"{dest.name}: sha256 mismatch (got {digest[:12]}..., deleted the partial file)")
    part.replace(dest)
    return "downloaded"


def extract_zip_safely(zip_path: Path, dest: Path, *, max_total_bytes: int = 4 << 30) -> dict[str, int]:
    """Extract only ``.png`` members of an untrusted archive below ``dest`` (no absolute paths, no ``..``, no
    symlinks, bounded total size). Members already on disk with the right size are not rewritten, so an
    interrupted extraction simply continues."""
    dest.mkdir(parents=True, exist_ok=True)
    base = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        if sum(i.file_size for i in infos) > max_total_bytes:
            raise DataError(f"{zip_path.name} expands to more than {max_total_bytes} bytes")
        extracted = skipped = present = 0
        for info in infos:
            name = info.filename
            parts = PurePosixPath(name).parts
            if name.startswith(("/", "\\")) or "\\" in name or ":" in name or ".." in parts:
                raise DataError(f"unsafe member path in {zip_path.name}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise DataError(f"symlink member in {zip_path.name}")
            target = (base / name).resolve()
            if target != base and base not in target.parents:
                raise DataError(f"member escapes the destination in {zip_path.name}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.suffix.lower() != ".png":
                skipped += 1
                continue
            if target.is_file() and target.stat().st_size == info.file_size:
                present += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            with zf.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            tmp.replace(target)
            extracted += 1
    return {"extracted": extracted, "skipped_non_png": skipped, "already_present": present}


def download_all(root: Path, *, log: Callable[[str], None] = print, client: Any = None) -> dict[str, str]:
    """Fetch the four stage-1 files into ``root/downloads`` and extract the two zips (idempotent)."""
    status: dict[str, str] = {}
    for name, digest in DOWNLOADS.items():
        log(f"download {name} ...")
        status[name] = download_file(
            BBBC038_URL + name, root / "downloads" / name, digest, client=client, log=log
        )
    for name, folder in EXTRACT_TO.items():
        res = extract_zip_safely(root / "downloads" / name, root / folder)
        status[f"extract:{folder}"] = (
            f"{res['extracted']} extracted, {res['already_present']} already present"
        )
    return status


# ------------------------------------------------------------------------------------------------ writing
def _write_if_changed(path: Path, data: bytes) -> bool:
    """Atomic write that leaves identical files untouched, so re-runs are cheap and byte-identical."""
    if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
        return False
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return True


def _png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb), "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _check_out_dir(root: Path, out: Path) -> None:
    """Refuse output locations that would mix generated files with (or delete) the source data."""
    sources = [root / "stage1_train", root / "stage1_test", root / "downloads"]
    if out == root or any(out == s or s in out.parents or out in s.parents for s in sources):
        raise DataError("--out must be a separate folder (not the dataset root or a source folder)")
    if out.exists() and not out.is_dir():
        raise DataError("--out exists and is not a folder")


def _prune(folder: Path, keep: set[str], suffixes: tuple[str, ...]) -> int:
    removed = 0
    for p in folder.iterdir():
        if p.is_file() and (p.name.endswith(".tmp") or (p.suffix in suffixes and p.name not in keep)):
            p.unlink()
            removed += 1
    return removed


def _describe(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "p95": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 4),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "max": round(float(a.max()), 4),
    }


@dataclass
class SplitStats:
    """Per-split accumulator for the summary (counts and fidelity, never pixel data)."""

    images: int = 0
    instances: int = 0
    source_masks: int = 0
    per_image: list[int] = field(default_factory=list)
    sizes: Counter[str] = field(default_factory=Counter)
    modality: Counter[str] = field(default_factory=Counter)
    ious: list[float] = field(default_factory=list)
    points: list[int] = field(default_factory=list)
    area_ratio: list[float] = field(default_factory=list)
    degenerate: int = 0
    multi_component: int = 0
    pixels_lost: int = 0
    masks_with_added_pixels: int = 0
    pixels_added: int = 0
    max_image: str | None = None
    max_count: int = -1

    def add_image(self, info: ImageInfo, records: Sequence[InstanceRecord]) -> None:
        kept = [r for r in records if r.line is not None]
        self.images += 1
        self.source_masks += len(records)
        self.instances += len(kept)
        if len(kept) > self.max_count:
            self.max_image, self.max_count = info.image_id, len(kept)
        self.per_image.append(len(kept))
        self.sizes[f"{info.width}x{info.height}"] += 1
        self.modality[info.modality] += 1
        for r in records:
            self.multi_component += r.n_components > 1
            self.pixels_lost += r.pixels_lost
            if r.line is None:
                self.degenerate += 1
                continue
            self.ious.append(r.iou)
            self.points.append(r.n_points)
            self.area_ratio.append(r.polygon_area / r.area if r.area else 0.0)
            self.masks_with_added_pixels += r.pixels_added > 0
            self.pixels_added += r.pixels_added

    def summary(self) -> dict[str, Any]:
        ious = np.asarray(self.ious) if self.ious else np.zeros(0)
        return {
            "images": self.images,
            "instances": self.instances,
            "instances_per_image": _describe(self.per_image),
            "image_with_most_instances": self.max_image,
            "image_sizes_wxh": dict(sorted(self.sizes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "modality_mix": {m: self.modality.get(m, 0) for m in MODALITIES},
            "modality_fraction": {
                m: round(self.modality.get(m, 0) / max(self.images, 1), 4) for m in MODALITIES
            },
            "fidelity": {
                "source_masks": self.source_masks,
                "degenerate_skipped": self.degenerate,
                "multi_component_masks": self.multi_component,
                "pixels_lost_to_largest_component": self.pixels_lost,
                "masks_with_added_pixels_holes_filled": self.masks_with_added_pixels,
                "pixels_added": self.pixels_added,
                "raster_iou": _describe(self.ious),
                "raster_iou_p01": round(float(np.percentile(ious, 1)), 4) if ious.size else None,
                "frac_iou_below_0.9": round(float((ious < 0.9).mean()), 6) if ious.size else None,
                "frac_iou_below_0.5": round(float((ious < 0.5).mean()), 6) if ious.size else None,
                "points_per_polygon": _describe(self.points),
                "shoelace_area_over_pixel_count": _describe(self.area_ratio),
            },
        }


def read_solution(path: Path) -> tuple[dict[str, list[str]], dict[str, tuple[int, int]], Counter[str]]:
    """stage1_solution.csv -> ({image_id: [rle, ...]}, {image_id: (height, width)}, usage counts)."""
    rles: dict[str, list[str]] = defaultdict(list)
    shapes: dict[str, tuple[int, int]] = {}
    usage: Counter[str] = Counter()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        need = {"ImageId", "EncodedPixels", "Height", "Width", "Usage"}
        if not need <= set(reader.fieldnames or []):
            raise DataError("stage1_solution.csv lacks the expected columns")
        for row in reader:
            iid, hw = row["ImageId"], (int(row["Height"]), int(row["Width"]))
            if shapes.setdefault(iid, hw) != hw:
                raise DataError("inconsistent Height/Width within one test image")
            usage[row["Usage"]] += 1
            if row["EncodedPixels"].strip():
                rles[iid].append(row["EncodedPixels"])
    return dict(rles), shapes, usage


def _display(path: Path, base: Path | None) -> str:
    """Repo-relative, then home-relative path; never an absolute user path in committed files."""
    path = path.resolve()
    if base is not None:
        try:
            return path.relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return "~/" + path.relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return path.name


def _yaml_text(out: Path, with_test: bool) -> str:
    doc: dict[str, Any] = {"path": str(out), "train": "images/train", "val": "images/val"}
    if with_test:
        doc["test"] = "images/test"
    doc["names"] = dict(CLASS_NAMES)
    head = (
        "# BBBC038v1 stage 1 - generated by scripts/prepare_bbbc038.py. Use ONLY after selections are frozen.\n"
        if with_test
        else "# BBBC038v1 stage 1 - generated by scripts/prepare_bbbc038.py. Train/val only: no test key.\n"
    )
    return head + yaml.safe_dump(doc, sort_keys=False)


def prepare(
    root: Path,
    out: Path,
    *,
    split_csv: Path,
    summary_path: Path,
    seed: int = 0,
    val_frac: float = 0.2,
    simplify_eps: float = 0.0,
    repo_root: Path | None = None,
    dup_params: DupParams | None = None,
    edge_params: EdgeParams | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Inspect, group, split and convert BBBC038 stage 1; write dataset, yamls, split CSV and summary JSON.

    Idempotent: outputs are deterministic, identical files are not rewritten, and stale images/labels (and
    Ultralytics ``*.cache`` files) in the managed folders are removed.
    """
    root, out = root.expanduser().resolve(), out.expanduser().resolve()
    _check_out_dir(root, out)
    train_dir, test_dir = root / "stage1_train", root / "stage1_test"
    solution_path = root / "downloads" / "stage1_solution.csv"
    if not solution_path.is_file():
        raise DataError("missing downloads/stage1_solution.csv (test labels)")
    dup_params, edge_params = dup_params or DupParams(), edge_params or EdgeParams()
    t0 = time.monotonic()

    # ---- pass 1: inspect images (modality, size, grayscale for hashing / border matching)
    train_ids, test_ids = scan_ids(train_dir), scan_ids(test_dir)
    log(f"inspect: {len(train_ids)} train images, {len(test_ids)} test images")
    train_info = {i: image_info(i, train_dir / i / "images" / f"{i}.png") for i in train_ids}
    test_info = {i: image_info(i, test_dir / i / "images" / f"{i}.png") for i in test_ids}
    extra_train_images = sum(len(list((train_dir / i / "images").glob("*.png"))) - 1 for i in train_ids)

    # ---- groups: near-duplicates + tile adjacency, train pool only (the split must not depend on test data)
    gray_train = {i: v.gray for i, v in train_info.items()}
    fp_train = fingerprints(gray_train, dup_params)
    dups, phash_only = near_duplicate_pairs(fp_train, params=dup_params)
    edges = find_tile_neighbours(gray_train, edge_params)
    links = [(p.a, p.b) for p in dups] + [(e.a, e.b) for e in edges]
    group_of = group_images(train_ids, links)
    stratum_of = {i: f"{v.modality}|{v.width}x{v.height}" for i, v in train_info.items()}
    split_of = split_groups(group_of, stratum_of, val_frac, seed)
    crossing = sum(split_of[a] != split_of[b] for a, b in links)
    if crossing:
        raise AssertionError("a linked pair crosses the split - grouping bug")
    group_sizes = Counter(Counter(group_of.values()).values())
    log(
        f"groups: {len(set(group_of.values()))} groups from {len(dups)} near-duplicate pairs and {len(edges)} tile edges"
    )

    # ---- test vs train overlap: report only
    fp_test = fingerprints({i: v.gray for i, v in test_info.items()}, dup_params)
    test_dups, test_phash_only = near_duplicate_pairs(fp_test, fp_train, dup_params)
    test_test_dups, _ = near_duplicate_pairs(fp_test, params=dup_params)
    pooled = {f"train/{i}": v.gray for i, v in train_info.items()} | {
        f"test/{i}": v.gray for i, v in test_info.items()
    }
    pooled_edges = find_tile_neighbours(pooled, edge_params)
    cross_edges = []
    test_test_edges = 0
    for e in pooled_edges:
        sa, ia = e.a.split("/", 1)
        sb, ib = e.b.split("/", 1)
        if sa == sb == "test":
            test_test_edges += 1
        elif sa != sb:
            t_id, r_id = (ia, ib) if sa == "test" else (ib, ia)
            cross_edges.append(
                {"test_id": t_id, "train_id": r_id, "train_split": split_of[r_id], "corr": e.corr}
            )

    # ---- pass 2: convert and write
    for sub in ("images", "labels"):
        for s in SPLITS:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    stats = {s: SplitStats() for s in SPLITS}
    written = Counter()
    expected: dict[str, set[str]] = {s: set() for s in SPLITS}

    def emit(split: str, info: ImageInfo, src_png: Path, records: Sequence[InstanceRecord]) -> None:
        rgb, _ = load_rgb(src_png)
        written["images"] += _write_if_changed(
            out / "images" / split / f"{info.image_id}.png", _png_bytes(rgb)
        )
        lines = [r.line for r in records if r.line is not None]
        text = ("\n".join(lines) + "\n") if lines else ""
        written["labels"] += _write_if_changed(out / "labels" / split / f"{info.image_id}.txt", text.encode())
        expected[split].add(info.image_id)
        stats[split].add_image(info, records)

    log("convert: stage1_train masks -> polygons")
    for i in train_ids:
        info = train_info[i]
        records = []
        for mp in sorted((train_dir / i / "masks").glob("*.png")):
            with Image.open(mp) as m:
                mask = np.asarray(m.convert("L")) > 0
            if mask.shape != (info.height, info.width):
                raise DataError(f"mask size differs from image size in {i}")
            records.append(convert_instance(mask, info.width, info.height, simplify_eps))
        emit(split_of[i], info, train_dir / i / "images" / f"{i}.png", records)

    log("convert: stage1_solution.csv run-lengths -> polygons")
    rles, shapes, usage = read_solution(solution_path)
    unknown = sorted(set(shapes) - set(test_ids))
    if unknown:
        raise DataError(f"{len(unknown)} solution rows refer to images missing from stage1_test")
    test_overlap_px = 0
    for i in test_ids:
        info = test_info[i]
        if i in shapes and shapes[i] != (info.height, info.width):
            raise DataError(f"solution Height/Width differ from the image size for {i}")
        records, acc = [], np.zeros((info.height, info.width), dtype=np.uint8)
        for rle in rles.get(i, []):
            mask = rle_decode(rle, info.height, info.width)
            acc += mask
            records.append(convert_instance(mask, info.width, info.height, simplify_eps))
        test_overlap_px += int((acc > 1).sum())
        emit("test", info, test_dir / i / "images" / f"{i}.png", records)

    pruned = 0
    for s in SPLITS:
        pruned += _prune(out / "images" / s, {f"{i}.png" for i in expected[s]}, (".png",))
        pruned += _prune(out / "labels" / s, {f"{i}.txt" for i in expected[s]}, (".txt",))
    if written["labels"] or pruned:  # stale Ultralytics label caches would hide the change
        for cache in (out / "labels").glob("*.cache"):
            cache.unlink()
            pruned += 1
    _write_if_changed(out / "data.yaml", _yaml_text(out, with_test=False).encode())
    _write_if_changed(out / "data_test.yaml", _yaml_text(out, with_test=True).encode())

    # ---- split CSV (committed; ids are public). Test rows carry group_id "test": the challenge fixed that set.
    rows = [(i, group_of[i], train_info[i].modality, split_of[i]) for i in train_ids]
    rows += [(i, "test", test_info[i].modality, "test") for i in test_ids]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_HEADER)
    writer.writerows(rows)
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    _write_if_changed(split_csv, buf.getvalue().encode())
    split_sha = hashlib.sha256(buf.getvalue().encode()).hexdigest()

    # ---- summary
    downloads = root / "downloads"
    files: dict[str, Any] = {}
    for name, digest in DOWNLOADS.items():
        p = downloads / name
        got = sha256_file(p) if p.is_file() else None
        files[name] = {
            "sha256": got,
            "expected": digest,
            "verified": None if digest is None or got is None else got == digest,
        }
    meta_path = downloads / "metadata.xlsx"
    train_sizes_hw = Counter(f"{v.height}x{v.width}" for v in train_info.values())
    group_size_hw: dict[str, str] = {}
    for i in train_ids:  # first member decides (edges only link equal sizes; on BBBC038 no group mixes sizes)
        group_size_hw.setdefault(group_of[i], f"{train_info[i].height}x{train_info[i].width}")
    groups_by_size_hw = Counter(group_size_hw.values())
    metadata = metadata_summary(meta_path, train_sizes_hw, groups_by_size_hw) if meta_path.is_file() else None

    per_split: dict[str, Any] = {}
    for s in SPLITS:
        d = stats[s].summary()
        if s != "test":
            d["groups"] = len({group_of[i] for i in expected[s]})
        per_split[s] = d
    strata_mix: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0})
    for i in train_ids:
        strata_mix[stratum_of[i]][split_of[i]] += 1
    max_inst = {s: max(stats[s].per_image, default=0) for s in SPLITS}
    tests_dup_list = [
        {
            "test_id": p.a,
            "train_id": p.b,
            "train_split": split_of[p.b],
            "phash_distance": p.phash_distance,
            "thumb_corr": p.thumb_corr,
        }
        for p in test_dups
    ]
    summary: dict[str, Any] = {
        "dataset": "BBBC038v1 (2018 Data Science Bowl stage 1)",
        "source": "https://bbbc.broadinstitute.org/BBBC038",
        "license": "CC0 1.0",
        "citation": "Caicedo et al., Nature Methods 16, 1247-1253 (2019); Ljosa et al., Nature Methods 9, 637 (2012)",
        "split_version": SPLIT_VERSION,
        "seed": seed,
        "val_frac_target": val_frac,
        "split_csv": _display(split_csv, repo_root),
        "split_csv_sha256": split_sha,
        "yolo_dataset": _display(out, repo_root),
        "files": files,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "conversion": {
            "contours": "cv2.findContours RETR_EXTERNAL + CHAIN_APPROX_SIMPLE (NONE fallback for 1-px shapes)",
            "multi_component": "largest 8-connected component kept",
            "simplify_eps_px": simplify_eps,
            "coordinates": "(pixel_index + 0.5) / size, 6 decimals",
            "fidelity_metric": "IoU of the written label line rasterised like Ultralytics (int truncation + "
            "cv2.fillPoly at native size) vs. the source mask",
            "images": "3-channel RGB PNG named <image_id>.png (alpha dropped, grayscale replicated)",
            "test_labels": "stage1_solution.csv run-lengths (column-major, 1-indexed), all rows",
            "solution_usage_rows": dict(usage),
            "test_mask_overlap_pixels": test_overlap_px,
            "train_dirs_with_extra_images": extra_train_images,
            "alpha_not_opaque_images": sum(
                v.alpha_not_opaque for v in [*train_info.values(), *test_info.values()]
            ),
        },
        "splits": per_split,
        "totals": {
            "images": sum(per_split[s]["images"] for s in SPLITS),
            "instances": sum(per_split[s]["instances"] for s in SPLITS),
            "train_val_groups": len(set(group_of.values())),
        },
        "max_instances_per_image": max_inst,
        "ultralytics_max_det_note": (
            f"max instances per image: train {max_inst['train']}, val {max_inst['val']}, test {max_inst['test']}; "
            "Ultralytics' default max_det=300 caps predictions per image, so use max_det >= 400 for val/test"
        ),
        "grouping": {
            "pool": "stage1_train only",
            "dup_params": asdict(dup_params),
            "edge_params": asdict(edge_params),
            "near_duplicate_pairs": len(dups),
            "near_duplicate_pairs_list": [asdict(p) for p in dups],
            "phash_only_candidates": phash_only,
            "tile_edges": dict(Counter(e.tier for e in edges)),
            **layout_diagnostics(edges),
            "groups": len(set(group_of.values())),
            "group_size_histogram": {str(k): v for k, v in sorted(group_sizes.items())},
            "largest_group": max(group_sizes) if group_sizes else 0,
            "linked_pairs_crossing_split": crossing,
            "stratum": "modality|WxH (image size is a proxy for source collection, see metadata check)",
            "strata_train_val": dict(sorted(strata_mix.items())),
            "metadata_groups_used": False,
        },
        "test_overlap": {
            "note": "reported only - test images were NOT removed; the decision is the authors'",
            "test_train_near_duplicate_pairs": len(test_dups),
            "test_images_near_duplicating_train": len({p.a for p in test_dups}),
            "test_train_phash_only_candidates": test_phash_only,
            "near_duplicates": tests_dup_list,
            "test_train_tile_edges": len(cross_edges),
            "test_images_adjacent_to_train_tiles": len({e["test_id"] for e in cross_edges}),
            "tile_edges": cross_edges,
            "test_test_near_duplicate_pairs": len(test_test_dups),
            "test_test_tile_edges": test_test_edges,
        },
        "metadata": metadata,
    }
    write_json_atomic(summary_path, summary)
    log(
        f"done in {time.monotonic() - t0:.0f}s: {dict(written)} files (re)written, {pruned} stale files removed"
    )
    return summary


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_if_changed(path, (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode())
