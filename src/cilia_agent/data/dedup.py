"""Near-duplicate check with a 64-bit perceptual hash (imagehash.phash).

Question answered: does any val frame have a near-copy in train, or any external test frame a near-copy in
train+val? A small Hamming distance between two pHashes means visually near-identical images. Only counts
are reported. The 'train_vs_train' line (nearest OTHER train frame, mostly a neighbour frame of the same
video) is a reference showing what "near-identical" looks like on this data: low-texture microscopy images
can be fairly close even across different videos, so the cross-split counts should be read against it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .yolo_dataset import list_images

THRESHOLDS = (4, 8)
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)  # bits set per byte value


def phash64(path: Path) -> int:
    """64-bit pHash as an integer (imagehash: 8x8 DCT low frequencies, thresholded at the median)."""
    import imagehash  # imported here so the rest of the data package works without it

    with Image.open(path) as im:
        return int(str(imagehash.phash(im, hash_size=8)), 16)


def hash_images(paths: list[Path]) -> np.ndarray:
    return np.array([phash64(p) for p in paths], dtype=np.uint64)


def min_hamming(
    query: np.ndarray, ref: np.ndarray, *, exclude_self: bool = False, chunk: int = 512
) -> np.ndarray:
    """For every query hash, the minimum Hamming distance to any ref hash (65 if ref is empty).

    Vectorised: XOR a (chunk x len(ref)) block of uint64 hashes, view the result as bytes and count bits
    with a 256-entry lookup table. 3000 x 3000 hashes take well under a second.
    ``exclude_self``: query IS ref; ignore the zero distance of a hash to itself.
    """
    query = np.asarray(query, dtype=np.uint64)
    ref = np.asarray(ref, dtype=np.uint64)
    out = np.full(len(query), 65, dtype=np.int64)
    if len(ref) == 0:
        return out
    for start in range(0, len(query), chunk):
        x = query[start : start + chunk, None] ^ ref[None, :]  # (c, m) uint64
        dist = _POPCOUNT8[x.view(np.uint8)].reshape(*x.shape, 8).sum(axis=-1, dtype=np.int64)
        if exclude_self:
            rows = np.arange(len(x))
            dist[rows, start + rows] = 65
        out[start : start + chunk] = dist.min(axis=1)
    return out


def _counts(dist: np.ndarray) -> dict[str, Any]:
    res: dict[str, Any] = {"n_query": int(len(dist))}
    for t in THRESHOLDS:
        res[f"min_dist_le_{t}"] = int((dist <= t).sum())
    res["min_dist_median"] = float(np.median(dist)) if len(dist) else None
    return res


def dedup_report(dataset: Path) -> dict[str, Any]:
    """Counts of near-duplicates between the splits of a prepared dataset (<dataset>/images/<split>)."""
    hashes = {s: hash_images(list_images(dataset / "images" / s)) for s in ("train", "val", "test")}
    report: dict[str, Any] = {
        "hash": "imagehash.phash 64-bit",
        "thresholds": list(THRESHOLDS),
        "n_images": {s: int(len(h)) for s, h in hashes.items()},
        "val_vs_train": _counts(min_hamming(hashes["val"], hashes["train"])),
        "train_vs_train_reference": _counts(min_hamming(hashes["train"], hashes["train"], exclude_self=True)),
    }
    if len(hashes["test"]):
        pool = np.concatenate([hashes["train"], hashes["val"]])
        report["test_vs_train_val"] = _counts(min_hamming(hashes["test"], pool))
    return report
