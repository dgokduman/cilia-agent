"""Content fingerprint of a YOLO dataset: WHAT was trained (or tested) on, independent of WHERE it lives.

The fingerprint is a sha256 over the sorted ``(split, path relative to the dataset root, sha256 of the file)``
of every image of the named splits and of its label file, plus the class names. Absolute paths, the machine
and the yaml's ``path:`` line never enter it, so moving the dataset to another folder or machine gives the
same fingerprint, while any changed, added or removed image or label changes it.

File hashes are memoised per process by (path, size, mtime), so a campaign of 18 runs reads the data once;
1-2k frames take a few seconds the first time. Nothing here prints or returns a file name: the result is a
digest and counts only (patient data).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

# Ultralytics IMG_FORMATS (data/utils.py); other files next to the images (e.g. the .npy disk cache) are ignored
IMG_SUFFIXES = frozenset(
    {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm", ".heic"}
)
SCHEMA = "data_fingerprint/1"

_FILE_CACHE: dict[tuple[str, int, int], str] = {}


class DataFingerprintError(ValueError):
    """The dataset cannot be fingerprinted (missing split, no images). The message names no file."""


def canonical_sha256(obj: Any) -> str:
    """sha256 of canonical JSON (sorted keys, no whitespace): the same object always gives the same hash."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def file_sha256(path: Path) -> str:
    """sha256 of a file's bytes, memoised by (resolved path, size, mtime_ns) for this process."""
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    cached = _FILE_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    _FILE_CACHE[key] = digest = h.hexdigest()
    return digest


def dataset_root(data_yaml: Path, cfg: dict[str, Any]) -> Path:
    """The ``path:`` of the yaml (``~`` expanded; relative = relative to the yaml), else the yaml's folder."""
    raw = cfg.get("path")
    root = Path(str(raw)).expanduser() if raw else data_yaml.parent
    return root if root.is_absolute() else (data_yaml.parent / root)


def label_path(image: Path) -> Path:
    """Ultralytics' img2label_paths: the LAST ``images`` folder becomes ``labels``, the suffix ``.txt``."""
    parts = list(image.parts)
    idx = max((i for i, p in enumerate(parts) if p == "images"), default=None)
    if idx is None:
        return image.with_suffix(".txt")  # Ultralytics then finds no label either: counted as missing
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def _images(root: Path, spec: Any) -> list[Path]:
    """Image files of one split entry: a folder (searched recursively), a txt list of images, or a list."""
    images: list[Path] = []
    for item in spec if isinstance(spec, list) else [spec]:
        p = Path(str(item)).expanduser()
        p = p if p.is_absolute() else root / p
        if p.is_dir():
            images += [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_SUFFIXES]
        elif p.is_file() and p.suffix.lower() == ".txt":
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                q = p.parent / line[2:] if line.startswith("./") else Path(line)
                q = q if q.is_absolute() else root / q
                if q.is_file() and q.suffix.lower() in IMG_SUFFIXES:
                    images.append(q)
    return sorted(set(images))


def _relative(path: Path, root: Path) -> str:
    """Posix path relative to the dataset root (never absolute)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:  # outside the root (absolute entry in a txt list): keep only the last parts
        return "/".join(path.parts[-3:])


def data_fingerprint(data_yaml: str | Path, splits: Sequence[str] = ("train", "val")) -> dict[str, Any]:
    """{"schema", "sha256", "splits": {split: {"images", "labels"}}, "names"}: counts and digests only.

    Raises DataFingerprintError if the yaml is missing, a split key is absent or a split has no images.
    """
    data_yaml = Path(data_yaml).expanduser()
    if not data_yaml.is_file():
        raise DataFingerprintError("data yaml not found")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    root = dataset_root(data_yaml, cfg)
    names = cfg.get("names")
    names = {str(k): str(v) for k, v in names.items()} if isinstance(names, dict) else names
    entries: list[tuple[str, str, str]] = []
    counts: dict[str, dict[str, int]] = {}
    for split in splits:
        if not cfg.get(split):
            raise DataFingerprintError(f"data yaml has no {split!r} split")
        images = _images(root, cfg[split])
        if not images:
            raise DataFingerprintError(f"split {split!r} has no images (is the data drive mounted?)")
        n_labels = 0
        for img in images:
            entries.append((split, _relative(img, root), file_sha256(img)))
            label = label_path(img)
            if label.is_file():
                n_labels += 1
                entries.append((split, _relative(label, root), file_sha256(label)))
            else:  # Ultralytics treats it as background; a label appearing later must change the hash
                entries.append((split, _relative(label, root), "missing"))
        counts[split] = {"images": len(images), "labels": n_labels}
    return {
        "schema": SCHEMA,
        "sha256": canonical_sha256({"names": names, "files": sorted(entries)}),
        "splits": counts,
        "names": names,
    }
