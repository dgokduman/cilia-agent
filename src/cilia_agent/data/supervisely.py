"""Supervisely export -> in-memory frames with normalised YOLO-seg polygons.

Supervisely export layout (from the Supervisely format documentation; the Supervisely SDK is NOT a
dependency, the JSON is simple enough to read directly):

* image project: ``meta.json`` + ``<dataset>/img/<image>`` + ``<dataset>/ann/<image>.json`` with
  ``{"size": {"width", "height"}, "objects": [{"classTitle", "geometryType", ...geometry...}]}``
* video project: ``meta.json`` + ``<dataset>/video/<video>`` + ``<dataset>/ann/<video>.json`` with
  ``{"size", "objects": [{"key", "classTitle"}], "frames": [{"index", "figures": [{"objectKey",
  "geometryType", "geometry": {...}}]}]}``

Geometries: ``polygon`` -> ``points.exterior`` (pixel [x, y]); holes in ``points.interior`` are IGNORED
because a YOLO-seg label line is a single closed outline (counted as ``polygon_holes_ignored``).
``bitmap`` -> ``bitmap.data`` (base64 of a zlib-compressed PNG mask) placed at ``bitmap.origin`` [x, y];
each connected component becomes one polygon. Other geometry types (rectangle, point, ...) are no masks
and are skipped with a count.
"""

from __future__ import annotations

import base64
import io
import json
import os
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .yolo_dataset import DataError, Frame, Polygon, image_size, is_hidden, list_images, map_class, short_hash

VIDEO_EXTS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm", ".mpg", ".mpeg"})
MIN_COMPONENT_AREA_PX = 8  # bitmap blobs smaller than this are annotation noise, not cilia
APPROX_EPSILON_PX = 0.7  # polygon simplification tolerance (sub-pixel: keeps thin cilia intact)


def _cv2() -> Any:
    """OpenCV is only needed for bitmaps and videos and ships with ultralytics; import lazily.
    Its native log messages can contain video paths, so they are silenced (errors are raised by us)."""
    os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
    try:
        import cv2
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise DataError("OpenCV (cv2) is required for bitmap/video annotations; install ultralytics") from e
    return cv2


# ---------------------------------------------------------------------------------------- project layout


def find_datasets(root: Path) -> tuple[list[Path], list[Path]]:
    """(image dataset dirs, video dataset dirs): every folder that has ann/ next to img/ or video/.
    Walking the whole tree also finds nested datasets and projects inside a parent folder."""
    image_ds: list[Path] = []
    video_ds: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        names = set(dirnames)
        if "ann" in names and "img" in names:
            image_ds.append(Path(dirpath))
        if "ann" in names and "video" in names:
            video_ds.append(Path(dirpath))
    return image_ds, video_ds


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise DataError(f"unreadable JSON annotation ({type(e).__name__})") from None


def _ann_index(ann_dir: Path) -> dict[str, Path]:
    """Annotation files are named '<media file name>.json' (e.g. frame.png.json)."""
    return {p.name[: -len(".json")]: p for p in sorted(ann_dir.glob("*.json")) if not is_hidden(p)}


def _lookup(index: dict[str, Path], media: Path) -> Path | None:
    return index.get(media.name) or index.get(media.stem)


def iter_image_annotations(ds_dir: Path) -> tuple[list[tuple[Path, dict | None]], int]:
    """[(image, annotation dict or None)], number of annotation files without an image."""
    index = _ann_index(ds_dir / "ann")
    pairs: list[tuple[Path, dict | None]] = []
    used: set[Path] = set()
    for img in list_images(ds_dir / "img"):
        ann_path = _lookup(index, img)
        if ann_path is not None:
            used.add(ann_path)
        pairs.append((img, read_json(ann_path) if ann_path else None))
    return pairs, len(index) - len(used)


def list_videos(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and not is_hidden(p) and p.suffix.lower() in VIDEO_EXTS
    )


def iter_video_annotations(ds_dir: Path) -> tuple[list[tuple[Path, dict | None]], int]:
    index = _ann_index(ds_dir / "ann")
    pairs: list[tuple[Path, dict | None]] = []
    used: set[Path] = set()
    for video in list_videos(ds_dir / "video"):
        ann_path = _lookup(index, video)
        if ann_path is not None:
            used.add(ann_path)
        pairs.append((video, read_json(ann_path) if ann_path else None))
    return pairs, len(index) - len(used)


def ann_size(ann: dict) -> tuple[int, int] | None:
    size = ann.get("size") or {}
    try:
        return int(size["width"]), int(size["height"])
    except (KeyError, TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------- geometries


def encode_bitmap(mask: np.ndarray) -> str:
    """Inverse of decode_bitmap, written the way Supervisely does it (2-colour palette PNG, index 0
    transparent). Used by the tests to build realistic fixtures."""
    im = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8))  # 'L' image with values 0/1
    im.putpalette([0, 0, 0, 255, 255, 255])  # turns it into a 'P' image; the values become palette indices
    buf = io.BytesIO()
    im.save(buf, format="PNG", transparency=0)
    return base64.b64encode(zlib.compress(buf.getvalue())).decode("ascii")


def decode_bitmap(data: str) -> np.ndarray:
    """base64 -> zlib -> PNG -> boolean mask. Supervisely puts the mask in the transparency (alpha) of a
    palette PNG; plain grey-level masks are also accepted (any non-zero pixel is foreground)."""
    try:
        raw = zlib.decompress(base64.b64decode(data))
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                return np.asarray(im.convert("RGBA"))[..., 3] > 0
            if im.mode == "P":
                return np.asarray(im) > 0  # palette indices: 0 = background
            return np.asarray(im.convert("L")) > 0
    except (ValueError, OSError, zlib.error) as e:
        raise DataError(f"undecodable bitmap annotation ({type(e).__name__})") from None


def mask_to_polygons(
    mask: np.ndarray,
    origin: tuple[float, float] = (0.0, 0.0),
    *,
    min_area: int = MIN_COMPONENT_AREA_PX,
    epsilon: float = APPROX_EPSILON_PX,
    stats: Counter[str] | None = None,
) -> list[np.ndarray]:
    """One outline (pixel x, y in the full image) per 8-connected component of ``mask``."""
    cv2 = _cv2()
    stats = stats if stats is not None else Counter()
    n, labels, comp_stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    polygons: list[np.ndarray] = []
    for i in range(1, n):  # label 0 is the background
        if comp_stats[i, cv2.CC_STAT_AREA] < min_area:
            stats["bitmap_tiny_components_skipped"] += 1
            continue
        contours, _ = cv2.findContours(
            (labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        outline = cv2.approxPolyDP(max(contours, key=len), epsilon, True).reshape(-1, 2)
        if len(outline) < 3:
            stats["degenerate_polygons_skipped"] += 1
            continue
        polygons.append(outline.astype(np.float64) + np.asarray(origin, dtype=np.float64))
    return polygons


def normalise(points: np.ndarray, width: int, height: int) -> list[float]:
    """Pixel [x, y] -> YOLO [x/width, y/height], clipped to [0, 1] (Ultralytics rejects values > 1)."""
    xy = np.clip(np.asarray(points, dtype=np.float64) / [width, height], 0.0, 1.0)
    return [round(float(v), 6) for v in xy.reshape(-1)]


def geometry_to_polygons(
    gtype: str, geometry: dict, width: int, height: int, stats: Counter[str]
) -> list[list[float]]:
    """Normalised outlines for one Supervisely figure (image object or video figure geometry)."""
    if gtype == "polygon":
        points = geometry.get("points") or {}
        exterior = np.asarray(points.get("exterior") or [], dtype=np.float64).reshape(-1, 2)
        stats["polygon_holes_ignored"] += len(points.get("interior") or [])
        if len(exterior) < 3:
            stats["degenerate_polygons_skipped"] += 1
            return []
        stats["polygons_from_polygon"] += 1
        return [normalise(exterior, width, height)]
    if gtype == "bitmap":
        bitmap = geometry.get("bitmap") or {}
        mask = decode_bitmap(bitmap.get("data", ""))
        outlines = mask_to_polygons(mask, tuple(bitmap.get("origin") or (0, 0)), stats=stats)
        stats["bitmaps"] += 1
        stats["polygons_from_bitmap"] += len(outlines)
        return [normalise(o, width, height) for o in outlines]
    stats["non_mask_geometries_skipped"] += 1
    return []


def _figures_to_polygons(
    figures: list[tuple[str, str, dict]], width: int, height: int, class_map, stats: Counter[str]
) -> list[Polygon]:
    """figures = [(class title, geometry type, geometry dict)]."""
    polygons: list[Polygon] = []
    for title, gtype, geometry in figures:
        cls = map_class(title, class_map)
        if cls is None:
            stats["objects_dropped_by_class_map"] += 1
            continue
        polygons += [(cls, p) for p in geometry_to_polygons(gtype, geometry, width, height, stats)]
    return polygons


# ------------------------------------------------------------------------------------------- conversion


def load_image_dataset(
    ds_dir: Path, root: Path, *, class_map: dict[str, int | None] | None, stats: Counter[str]
) -> list[Frame]:
    """Frames of one Supervisely image dataset. An image WITHOUT an annotation file is skipped (unknown is
    not the same as empty); an annotation with no objects becomes an empty label file (background)."""
    pairs, orphans = iter_image_annotations(ds_dir)
    stats["annotations_without_image"] += orphans
    dataset = ds_dir.relative_to(root).as_posix()
    frames: list[Frame] = []
    for img, ann in pairs:
        if ann is None:
            stats["images_without_annotation_skipped"] += 1
            continue
        size = ann_size(ann) or image_size(img)
        if size is None:
            stats["images_unreadable_skipped"] += 1
            continue
        figures = [(o.get("classTitle", ""), o.get("geometryType", ""), o) for o in ann.get("objects") or []]
        frames.append(
            Frame(
                image=img,
                uid=img.relative_to(root).as_posix(),
                dataset=dataset,
                source_name=Path(img.name).stem,
                polygons=_figures_to_polygons(figures, *size, class_map, stats),
                width=size[0],
                height=size[1],
            )
        )
    return frames


def extract_frames(video: Path, indices: set[int], dest: Path) -> dict[int, Path]:
    """Decode the video sequentially (exact, unlike seeking) and save only the requested frames as PNG.

    The bundled FFmpeg backend is forced so macOS and Windows decode identically (and because the macOS
    default backend prints file paths). ``cv2.imencode(...).tofile`` instead of ``cv2.imwrite`` so
    non-ASCII Windows output paths work."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise DataError("OpenCV could not open a video (unsupported codec, or a non-ASCII path on Windows)")
    dest.mkdir(parents=True, exist_ok=True)
    saved: dict[int, Path] = {}
    index, last = 0, max(indices, default=-1)
    try:
        while index <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if index in indices:
                path = dest / f"{index:06d}.png"
                ok, buf = cv2.imencode(".png", frame)
                if ok:
                    buf.tofile(str(path))
                    saved[index] = path
            index += 1
    finally:
        cap.release()
    return saved


def load_video_dataset(
    ds_dir: Path, root: Path, *, class_map: dict[str, int | None] | None, staging: Path, stats: Counter[str]
) -> list[Frame]:
    """Annotated frames of one Supervisely video dataset (frames listed in the annotation only)."""
    pairs, orphans = iter_video_annotations(ds_dir)
    stats["annotations_without_video"] += orphans
    dataset = ds_dir.relative_to(root).as_posix()
    frames: list[Frame] = []
    for video, ann in pairs:
        if ann is None:
            stats["videos_without_annotation_skipped"] += 1
            continue
        size = ann_size(ann)
        if size is None:
            stats["videos_without_size_skipped"] += 1
            continue
        titles = {o.get("key"): o.get("classTitle", "") for o in ann.get("objects") or []}
        wanted: dict[int, list[Polygon]] = {}
        for fr in ann.get("frames") or []:
            figures = [
                (titles.get(f.get("objectKey"), ""), f.get("geometryType", ""), f.get("geometry") or {})
                for f in fr.get("figures") or []
            ]
            wanted[int(fr["index"])] = _figures_to_polygons(figures, *size, class_map, stats)
        video_key = video.relative_to(root).as_posix()
        saved = extract_frames(video, set(wanted), staging / short_hash(video_key))
        stats["video_frames_missing"] += len(wanted) - len(saved)
        stats["videos_converted"] += 1
        for index, path in sorted(saved.items()):
            frames.append(
                Frame(
                    image=path,
                    uid=f"{video_key}#{index}",
                    dataset=dataset,
                    source_name=f"{Path(video.name).stem}_{index}",
                    polygons=wanted[index],
                    width=size[0],
                    height=size[1],
                    video=video_key,
                )
            )
    return frames


def load_supervisely(
    root: Path, *, class_map: dict[str, int | None] | None = None, staging: Path | None = None
) -> tuple[list[Frame], Counter[str]]:
    """All frames of a Supervisely image and/or video project under ``root``.
    ``staging`` is the folder for frames extracted from videos (needed only for video projects)."""
    image_ds, video_ds = find_datasets(root)
    if not image_ds and not video_ds:
        raise DataError("no Supervisely dataset found (expected folders with ann/ + img/ or ann/ + video/)")
    stats: Counter[str] = Counter()
    frames: list[Frame] = []
    for ds in image_ds:
        frames += load_image_dataset(ds, root, class_map=class_map, stats=stats)
    if video_ds:
        if staging is None:
            raise DataError("a staging folder is required to extract frames from Supervisely videos")
        for ds in video_ds:
            frames += load_video_dataset(ds, root, class_map=class_map, staging=staging, stats=stats)
    return frames, stats
