"""Inventory of an unknown annotation export: STRUCTURE AND COUNTS ONLY.

The output of this module is meant to be shared (in an issue or a message), so it never contains file names,
folder names below the root, dataset or video names, paths or image content. It contains: format guess,
counts, geometry types, class names (label names such as 'cilia', truncated to 40 characters), histograms
(objects per image, image sizes) and grouping signals. Unknown strings found in the data (extensions,
geometry types, project types) are only reported if they are on a fixed allowlist; otherwise 'other'.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from . import supervisely as sly
from .split import DEFAULT_GROUP_REGEX, group_warnings
from .yolo_dataset import IMG_EXTS, DataError, find_yolo_pairs, image_size, parse_yolo_label

KNOWN_EXTS = (
    IMG_EXTS | sly.VIDEO_EXTS | {".json", ".txt", ".xml", ".yaml", ".yml", ".csv", ".zip", ".gz", ".tar"}
)
KNOWN_GEOMETRIES = {
    "polygon",
    "bitmap",
    "rectangle",
    "polyline",
    "point",
    "graph",
    "alpha_mask",
    "cuboid",
    "any",
}
KNOWN_PROJECT_TYPES = {"images", "videos", "volumes", "point_clouds", "point_cloud_episodes"}
KNOWN_SPLIT_DIRS = {"train", "val", "valid", "validation", "test"}
MAX_LABEL_CHARS = 40
_BUCKETS = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 50)]


def _label(text: Any) -> str:
    text = str(text)
    return text if len(text) <= MAX_LABEL_CHARS else text[: MAX_LABEL_CHARS - 3] + "..."


def _allow(value: Any, allowed: set[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "other"


def count_histogram(values: list[int]) -> dict[str, int]:
    """Bucketed histogram ('0', '1', ..., '6-10', '11-20', '21-50', '>50') of e.g. objects per image."""
    hist: Counter[str] = Counter()
    for v in values:
        bucket = next((f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in _BUCKETS if lo <= v <= hi), ">50")
        hist[bucket] += 1
    order = [f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in _BUCKETS] + [">50"]
    return {k: hist[k] for k in order if hist[k]}


def size_histogram(sizes: list[tuple[int, int] | None], top: int = 8) -> dict[str, int]:
    counts = Counter(f"{s[0]}x{s[1]}" if s else "unreadable" for s in sizes)
    hist = dict(counts.most_common(top))
    if sum(counts.values()) > sum(hist.values()):
        hist["other"] = sum(counts.values()) - sum(hist.values())
    return hist


def _walk(root: Path) -> tuple[list[Path], int, int]:
    """All visible files (sorted), number of folders, maximum folder depth below root."""
    files: list[Path] = []
    n_dirs = max_depth = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        n_dirs += len(dirnames)
        max_depth = max(max_depth, len(Path(dirpath).relative_to(root).parts))
        files += [Path(dirpath) / f for f in sorted(filenames) if not f.startswith(".")]
    return files, n_dirs, max_depth


# ---------------------------------------------------------------------------------------------- sections


def _sly_meta(meta_files: list[Path]) -> list[dict[str, Any]]:
    projects = []
    for path in meta_files:
        try:
            meta = sly.read_json(path)
        except DataError:
            meta = None
        if not isinstance(meta, dict):
            projects.append({"readable": False})
            continue
        classes = meta.get("classes") or []
        projects.append(
            {
                "project_type": _allow(meta.get("projectType", "images"), KNOWN_PROJECT_TYPES),
                "classes": [
                    {"name": _label(c.get("title", "")), "shape": _allow(c.get("shape"), KNOWN_GEOMETRIES)}
                    for c in classes
                    if isinstance(c, dict)
                ],
            }
        )
    return projects


def _sly_images(datasets: list[Path]) -> dict[str, Any]:
    geometries: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    objects_per_image: list[int] = []
    sizes: list[tuple[int, int] | None] = []
    frames_per_dataset: list[int] = []
    no_ann = orphan_ann = no_figures = holes = 0
    for ds in datasets:
        pairs, orphans = sly.iter_image_annotations(ds)
        orphan_ann += orphans
        frames_per_dataset.append(len(pairs))
        for img, ann in pairs:
            if ann is None:
                no_ann += 1
                sizes.append(image_size(img))
                continue
            sizes.append(sly.ann_size(ann) or image_size(img))
            objects = [o for o in ann.get("objects") or [] if isinstance(o, dict)]
            objects_per_image.append(len(objects))
            no_figures += not objects
            for o in objects:
                geometries[_allow(o.get("geometryType"), KNOWN_GEOMETRIES)] += 1
                classes[_label(o.get("classTitle", ""))] += 1
                holes += len((o.get("points") or {}).get("interior") or [])
    return {
        "datasets": len(datasets),
        "images": len(sizes),
        "annotation_files": len(objects_per_image) + orphan_ann,
        "images_without_annotation_file": no_ann,
        "annotation_files_without_image": orphan_ann,
        "annotated_frames_without_figures": no_figures,
        "figure_geometry_counts": dict(geometries),
        "figure_class_counts": dict(classes),
        "polygon_holes": holes,
        "objects_per_image_hist": count_histogram(objects_per_image),
        "image_size_hist": size_histogram(sizes),
        "images_per_dataset_hist": count_histogram(frames_per_dataset),
    }


def _sly_videos(datasets: list[Path]) -> dict[str, Any]:
    geometries: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    figures_per_frame: list[int] = []
    annotated_frames_per_video: list[int] = []
    sizes: list[tuple[int, int] | None] = []
    no_ann = orphan_ann = n_videos = 0
    for ds in datasets:
        pairs, orphans = sly.iter_video_annotations(ds)
        orphan_ann += orphans
        for _video, ann in pairs:
            n_videos += 1
            if ann is None:
                no_ann += 1
                continue
            sizes.append(sly.ann_size(ann))
            titles = {
                o.get("key"): o.get("classTitle", "") for o in ann.get("objects") or [] if isinstance(o, dict)
            }
            frames = [f for f in ann.get("frames") or [] if isinstance(f, dict)]
            annotated_frames_per_video.append(len(frames))
            for fr in frames:
                figures = [f for f in fr.get("figures") or [] if isinstance(f, dict)]
                figures_per_frame.append(len(figures))
                for fig in figures:
                    geometries[_allow(fig.get("geometryType"), KNOWN_GEOMETRIES)] += 1
                    classes[_label(titles.get(fig.get("objectKey"), ""))] += 1
    return {
        "datasets": len(datasets),
        "videos": n_videos,
        "videos_without_annotation_file": no_ann,
        "annotation_files_without_video": orphan_ann,
        "annotated_frames_total": len(figures_per_frame),
        "annotated_frames_per_video_hist": count_histogram(annotated_frames_per_video),
        "figures_per_annotated_frame_hist": count_histogram(figures_per_frame),
        "figure_geometry_counts": dict(geometries),
        "figure_class_counts": dict(classes),
        "frame_size_hist": size_histogram(sizes),
    }


def _yolo(pairs: list[tuple[Path, Path | None]], root: Path, yaml_files: list[Path]) -> dict[str, Any]:
    stats: Counter[str] = Counter()
    class_ids: Counter[str] = Counter()
    objects_per_image: list[int] = []
    split_dirs: Counter[str] = Counter()
    for img, label in pairs:
        parts = img.relative_to(root).parts[:-1]
        for p in parts:
            if p.lower() in KNOWN_SPLIT_DIRS:
                split_dirs[p.lower()] += 1
        if label is None:
            continue
        polygons = parse_yolo_label(label, stats)
        objects_per_image.append(len(polygons))
        class_ids.update(str(cls) for cls, _ in polygons)
    names: list[str] = []
    for y in yaml_files:  # class names from a data.yaml, if any (paths inside it are NOT reported)
        try:
            data = yaml.safe_load(y.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            continue
        found = data.get("names") if isinstance(data, dict) else None
        if isinstance(found, dict | list):
            names += [_label(n) for n in (found.values() if isinstance(found, dict) else found)]
    return {
        "images": len(pairs),
        "images_with_label_file": len(objects_per_image),
        "images_without_label_file": len(pairs) - len(objects_per_image),
        "empty_label_files": objects_per_image.count(0),
        "polygon_instances": sum(objects_per_image),
        "bbox_only_lines": stats["bbox_lines_skipped"],
        "invalid_lines": stats["invalid_label_lines"],
        "class_id_counts": dict(class_ids),
        "class_names_in_yaml": names,
        "images_in_split_folders": dict(split_dirs),
        "objects_per_image_hist": count_histogram(objects_per_image),
        "image_size_hist": size_histogram([image_size(img) for img, _ in pairs]),
    }


def _coco(json_files: list[Path]) -> dict[str, Any] | None:
    """COCO-style JSON (images/annotations/categories) is only detected and counted, not converted."""
    found = {"files": 0, "images": 0, "annotations": 0, "categories": [], "segmentation_kinds": Counter()}
    for path in json_files:
        if path.stat().st_size > 500 * 2**20:
            continue
        try:
            data = sly.read_json(path)
        except DataError:
            continue
        if not (isinstance(data, dict) and {"images", "annotations"} <= data.keys()):
            continue
        found["files"] += 1
        found["images"] += len(data.get("images") or [])
        anns = data.get("annotations") or []
        found["annotations"] += len(anns)
        found["categories"] += [
            _label(c.get("name", "")) for c in data.get("categories") or [] if isinstance(c, dict)
        ]
        for a in anns:
            seg = a.get("segmentation") if isinstance(a, dict) else None
            found["segmentation_kinds"]["polygon" if isinstance(seg, list) else "rle" if seg else "none"] += 1
    if not found["files"]:
        return None
    found["segmentation_kinds"] = dict(found["segmentation_kinds"])
    return found


def _grouping(stems: list[str], n_datasets: int, n_parent_dirs: int, n_videos: int) -> dict[str, Any]:
    regex = re.compile(DEFAULT_GROUP_REGEX, re.IGNORECASE)
    groups: Counter[str] = Counter()
    unmatched = 0
    for stem in stems:
        m = regex.match(stem)
        if m:
            groups[m.group("group").strip().lower()] += 1
        else:
            unmatched += 1
    return {
        "default_regex": DEFAULT_GROUP_REGEX,
        "frames_checked": len(stems),
        "frames_matching_regex": len(stems) - unmatched,
        "frames_not_matching_regex": unmatched,
        "distinct_groups_from_regex": len(groups),
        "frames_per_regex_group_hist": count_histogram(list(groups.values())),
        "supervisely_datasets": n_datasets,
        "supervisely_videos": n_videos,
        "distinct_image_folders": n_parent_dirs,
        "warnings": group_warnings(len(groups), len(stems)) if stems else [],
    }


# ------------------------------------------------------------------------------------------------- main


def inventory(root: Path) -> dict[str, Any]:
    """Build the structure/counts report for an unknown export under ``root``."""
    root = Path(root)
    if not root.is_dir():
        raise DataError("the given root is not a folder")
    files, n_dirs, max_depth = _walk(root)
    image_ds, video_ds = sly.find_datasets(root)
    sly_dirs = {ds / sub for ds in image_ds for sub in ("ann", "img")} | {
        ds / sub for ds in video_ds for sub in ("ann", "video")
    }
    in_sly = [f for f in files if f.parent in sly_dirs]
    others = [f for f in files if f.parent not in sly_dirs]
    report: dict[str, Any] = {
        "root": "<given root>",
        "files": len(files),
        "folders": n_dirs,
        "max_folder_depth": max_depth,
        "files_by_extension": dict(
            Counter(_allow(f.suffix.lower(), KNOWN_EXTS) for f in files).most_common()
        ),
    }
    formats = []
    meta_files = [f for f in others if f.name == "meta.json"]
    if meta_files:
        report["supervisely_meta"] = _sly_meta(meta_files)
    if image_ds:
        formats.append("supervisely_images")
        report["supervisely_images"] = _sly_images(image_ds)
    if video_ds:
        formats.append("supervisely_videos")
        report["supervisely_videos"] = _sly_videos(video_ds)

    pairs = [(i, lbl) for i, lbl in find_yolo_pairs(root) if i.parent not in sly_dirs]
    if any(lbl is not None for _, lbl in pairs):
        formats.append("yolo_seg")
        yaml_files = [f for f in others if f.suffix.lower() in {".yaml", ".yml"}]
        report["yolo"] = _yolo(pairs, root, yaml_files)
        loose_images = []
    else:
        loose_images = [i for i, _ in pairs]
    coco = _coco([f for f in others if f.suffix.lower() == ".json" and f.name != "meta.json"])
    if coco:
        formats.append("coco_json")
        report["coco"] = coco
    if loose_images:
        report["images_outside_known_formats"] = {
            "images": len(loose_images),
            "image_size_hist": size_histogram([image_size(p) for p in loose_images]),
        }
        if not formats:
            formats.append("plain_images")

    all_images = [f for f in in_sly if f.suffix.lower() in IMG_EXTS] + [i for i, _ in pairs]
    n_videos = report.get("supervisely_videos", {}).get("videos", 0)
    report["grouping"] = _grouping(
        [p.stem for p in all_images],
        len(image_ds) + len(video_ds),
        len({p.parent for p in all_images}),
        n_videos,
    )
    report["format_guess"] = (
        formats[0] if len(formats) == 1 else ("mixed:" + "+".join(formats) if formats else "unknown")
    )
    return report


def detect_format(root: Path) -> str:
    """'supervisely' or 'yolo' for `convert --format auto`."""
    image_ds, video_ds = sly.find_datasets(root)
    if image_ds or video_ds:
        return "supervisely"
    if any(label is not None for _, label in find_yolo_pairs(root)):
        return "yolo"
    raise DataError(
        "no supported format found (Supervisely project or YOLO-seg folder); run 'inventory' first"
    )


def format_report(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=True)
