"""YOLO-seg dataset I/O: read an existing YOLO-seg folder and write the anonymised output dataset.

Output layout (what Ultralytics expects):

    <out>/images/{train,val[,test]}/g<grouphash>_f<framehash>.<ext>
    <out>/labels/{train,val[,test]}/g<grouphash>_f<framehash>.txt   one line per instance: 0 x1 y1 x2 y2 ...
    <out>/data.yaml        path + train + val + names, and NO test key: the search cannot touch the test set
    <out>/data_test.yaml   only with a test split (--test-src or --test-frac); used once, after the freeze

Privacy: source names (videos, datasets, files) are only ever hashed. Output names carry hashes only, so
nothing patient-related can leak into Ultralytics logs, label caches or plots.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
CLASS_NAMES = {0: "cilia"}
# Folder names that describe an old split, not a source video; stripped from the "dataset" group key so a
# video that was split across train/ and val/ before still becomes ONE group (no leakage).
_SPLIT_DIR_NAMES = frozenset({"images", "train", "val", "valid", "validation", "test"})

Polygon = tuple[int, list[float]]  # (class id, [x1, y1, x2, y2, ...]) normalised to [0, 1]


class DataError(Exception):
    """A problem with the input data. Messages must never contain file, folder or video names."""


def short_hash(text: str) -> str:
    """Anonymous, stable identifier: sha256(name)[:10] (40 bits; collisions are checked by the caller)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def is_hidden(path: Path) -> bool:
    """Skip dot-files such as macOS '._frame.png' resource forks, which look like images but are not."""
    return path.name.startswith(".")


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and not is_hidden(p) and p.suffix.lower() in IMG_EXTS
    )


def image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from the image header only (Pillow opens lazily; pixels are not decoded)."""
    try:
        with Image.open(path) as im:
            return im.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


@dataclass
class Frame:
    """One labelled frame in memory. ``uid``, ``dataset``, ``source_name`` and ``video`` are RAW source
    names: they are used for grouping and hashing only and must never be printed or written out."""

    image: Path
    uid: str  # unique raw id: relative source path (images) or "<video path>#<frame index>"
    dataset: str  # raw dataset / folder key (for --group-by dataset)
    source_name: str  # raw file stem, matched by the group regex
    polygons: list[Polygon] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    video: str | None = None  # set for frames extracted from a video: the video IS the group


def parse_class_map(text: str | None) -> dict[str, int | None] | None:
    """'cilia=0,debris=drop' -> {'cilia': 0, 'debris': None}. None means: map every class to 0 (default).

    Keys are Supervisely class titles or, for YOLO input, the source class id as text. Classes not listed
    are dropped. The output is single-class, so the only allowed target id is 0.
    """
    if not text:
        return None
    mapping: dict[str, int | None] = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise DataError("--class-map must look like 'cilia=0,other=drop'")
        value = value.strip().lower()
        if value == "drop":
            mapping[key.strip()] = None
        elif value == "0":
            mapping[key.strip()] = 0
        else:
            raise DataError(
                "--class-map targets must be 0 (cilia) or 'drop': the output dataset is single-class"
            )
    return mapping


def map_class(key: str, class_map: dict[str, int | None] | None) -> int | None:
    """Output class id for a source class (None = drop the object)."""
    if class_map is None:
        return 0
    return class_map.get(key)


# ----------------------------------------------------------------------------------------- reading YOLO-seg


def find_yolo_pairs(root: Path) -> list[tuple[Path, Path | None]]:
    """Pair every image under ``root`` with its label file.

    Uses the Ultralytics rule (last '/images/' path part -> '/labels/', suffix -> .txt) and falls back to a
    .txt next to the image (flat folders).
    """
    pairs: list[tuple[Path, Path | None]] = []
    images = [
        p
        for p in root.rglob("*")
        if p.suffix.lower() in IMG_EXTS
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
        and p.is_file()
    ]
    for img in sorted(images, key=lambda p: p.relative_to(root).as_posix()):
        parts = list(img.relative_to(root).parts)
        label: Path | None = None
        if "images" in parts[:-1]:
            i = len(parts) - 2 - parts[-2::-1].index("images")
            cand = root.joinpath(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            label = cand if cand.is_file() else None
        if label is None and img.with_suffix(".txt").is_file():
            label = img.with_suffix(".txt")
        pairs.append((img, label))
    return pairs


def parse_yolo_label(path: Path, stats: Counter[str]) -> list[tuple[int, list[float]]]:
    """Polygon lines 'cls x1 y1 x2 y2 x3 y3 ...'. Box-only lines (5 values) cannot become masks: skipped."""
    polygons: list[tuple[int, list[float]]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if not tokens:
            continue
        try:
            cls = int(float(tokens[0]))
            values = [float(v) for v in tokens[1:]]
        except ValueError:
            stats["invalid_label_lines"] += 1
            continue
        if len(values) == 4:
            stats["bbox_lines_skipped"] += 1
        elif len(values) < 6 or len(values) % 2:
            stats["invalid_label_lines"] += 1
        else:
            polygons.append((cls, [min(max(v, 0.0), 1.0) for v in values]))
    return polygons


def read_yolo_folder(
    root: Path, *, class_map: dict[str, int | None] | None = None, missing_labels: str = "skip"
) -> tuple[list[Frame], Counter[str]]:
    """Load an existing YOLO-seg folder. Any old train/val split in it is ignored: we re-split by video.

    ``missing_labels``: 'skip' (default: an image without a label file is treated as NOT annotated) or
    'empty' (Ultralytics convention: no label file = background frame).
    """
    stats: Counter[str] = Counter()
    frames: list[Frame] = []
    for img, label in find_yolo_pairs(root):
        if label is None:
            stats["images_without_label"] += 1
            if missing_labels != "empty":
                continue
        polygons: list[Polygon] = []
        for cls, coords in parse_yolo_label(label, stats) if label else []:
            out_cls = map_class(str(cls), class_map)
            if out_cls is None:
                stats["objects_dropped_by_class_map"] += 1
            else:
                polygons.append((out_cls, coords))
        stats["polygon_instances"] += len(polygons)
        rel = img.relative_to(root)
        size = image_size(img)
        frames.append(
            Frame(
                image=img,
                uid=rel.as_posix(),
                dataset="/".join(p for p in rel.parts[:-1] if p.lower() not in _SPLIT_DIR_NAMES),
                source_name=img.stem,
                polygons=polygons,
                width=size[0] if size else None,
                height=size[1] if size else None,
            )
        )
    return frames, stats


# ------------------------------------------------------------------------------------------ writing output


def prepare_output_dir(out: Path, *, overwrite: bool) -> None:
    """Refuse to mix a new dataset with stale files (old images or Ultralytics label caches)."""
    stale = [out / "images", out / "labels"]
    if any(p.exists() for p in stale):
        if not overwrite:
            raise DataError(
                "the output folder already contains images/ or labels/; pass --overwrite to replace"
            )
        for p in stale:
            shutil.rmtree(p, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path) -> str:
    """Hardlink (no extra disk space) and fall back to a copy, e.g. across drives. No symlinks: they need
    special privileges on Windows."""
    try:
        os.link(src, dst)
        return "hardlinked"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def format_label(polygons: list[Polygon]) -> str:
    return "".join(f"{cls} " + " ".join(f"{v:.6f}" for v in coords) + "\n" for cls, coords in polygons)


def write_dataset(out: Path, items: list[tuple[str, str, Frame]]) -> Counter[str]:
    """Write (split, anonymous stem, frame) items into ``out`` and generate the data yaml files."""
    stats: Counter[str] = Counter()
    for split, stem, frame in items:
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        dst = img_dir / f"{stem}{frame.image.suffix.lower()}"
        if dst.exists():
            raise DataError("two frames map to the same anonymous name (duplicate source frame?)")
        stats[link_or_copy(frame.image, dst)] += 1
        (lbl_dir / f"{stem}.txt").write_text(format_label(frame.polygons), encoding="utf-8", newline="\n")
    write_data_yamls(out, has_test=any(split == "test" for split, _, _ in items))
    return stats


def write_data_yamls(out: Path, *, has_test: bool) -> None:
    """data.yaml has NO test key (search + selection only). data_test.yaml exists only with a test set."""
    base = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(CLASS_NAMES),
    }
    header = "# Generated by scripts/prepare_data.py. "
    (out / "data.yaml").write_text(
        header + "Train/val only: NO test key by design.\n" + yaml.safe_dump(base, sort_keys=False),
        encoding="utf-8",
    )
    test_yaml = out / "data_test.yaml"
    if has_test:
        test_yaml.write_text(
            header
            + "Held-out test set: use ONCE, after selections are frozen.\n"
            + yaml.safe_dump({**base, "test": "images/test"}, sort_keys=False),
            encoding="utf-8",
        )
    elif test_yaml.exists():
        test_yaml.unlink()
