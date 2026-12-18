"""Train/val split by SOURCE VIDEO, never by frame.

Neighbouring frames of one video are near-identical, so a frame-level split would put almost the same
image in train and val and inflate the validation score that every search method optimises. Each frame
therefore gets a group id (its source video) and whole groups are assigned to train or val.

Group id, in order of preference:
1. the video itself (frames extracted from a Supervisely video project),
2. ``--group-by dataset``: the Supervisely dataset (or, for YOLO input, the image's folder),
3. a filename regex (default below) that strips the frame number from the file stem.

When in doubt, merging two videos into one group is safe (it only makes the split coarser); splitting one
video into two groups is the dangerous direction. That is why group keys are lower-cased and why frames
that the regex cannot parse are an error instead of becoming single-frame groups.

The external test set must come from OTHER videos: a test group id that also occurs in train/val (the same
video name) is an error (``check_test_overlap``) unless it is explicitly allowed (``--allow-test-overlap``),
in which case the count is recorded in the summary.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .yolo_dataset import CLASS_NAMES, DataError, Frame, short_hash

# '<video>_frame_0012', '<video>-000123', '<video>_12', '<video> frame 7', '<video>.mp4_000012'
# -> group '<video>'. The group is matched lazily, so it stops at the LAST separator before the number.
DEFAULT_GROUP_REGEX = r"^(?P<group>.+?)(?:[ _.-]*frame[ _.-]*|[ _.-]+)\d+$"
SPLITS = ("train", "val", "test")
MIN_GROUPS_WARN = 5  # fewer source videos than this cannot give a meaningful 80/20 split by video


@dataclass
class SplitRow:
    frame: Frame
    frame_id: str  # sha256(uid)[:10]
    group_id: str  # sha256(group key)[:10]
    split: str

    @property
    def out_stem(self) -> str:
        return f"g{self.group_id}_f{self.frame_id}"


def compile_group_regex(pattern: str | None) -> re.Pattern[str]:
    regex = re.compile(pattern or DEFAULT_GROUP_REGEX, re.IGNORECASE)
    if regex.groups == 0:
        raise DataError("--group-regex needs a capture group, preferably named (?P<group>...)")
    return regex


def group_key(frame: Frame, *, by: str, regex: re.Pattern[str]) -> str | None:
    """Raw group key of a frame (None if the regex does not match). Never printed; only hashed."""
    if frame.video is not None:
        key = frame.video
    elif by == "dataset":
        key = frame.dataset
    else:
        m = regex.match(frame.source_name)
        if m is None:
            return None
        key = m.group("group") if "group" in regex.groupindex else m.group(1)
    return (key or "").strip().lower()


def assign_groups(frames: list[Frame], *, by: str, regex: re.Pattern[str], strict: bool = True) -> list[str]:
    """Group key per frame. ``strict`` (train/val pool): unmatched frames are an error, because guessing a
    group could split one video across train and val. Non-strict (test set): unmatched -> 'unmatched'."""
    keys = [group_key(f, by=by, regex=regex) for f in frames]
    unmatched = sum(k is None for k in keys)
    if unmatched and strict:
        raise DataError(
            f"{unmatched} of {len(frames)} frames do not match the group regex; run 'inventory' and pass "
            "--group-regex '<pattern with (?P<group>...)>' or --group-by dataset"
        )
    return [k if k is not None else "unmatched" for k in keys]


def group_warnings(n_groups: int, n_frames: int) -> list[str]:
    """Plausibility check of the grouping (expected here: ~50 videos for ~1000 frames)."""
    warnings = []
    if n_groups < MIN_GROUPS_WARN:
        warnings.append(
            f"only {n_groups} groups (source videos) for {n_frames} frames: the grouping may not capture the "
            "video id (compare with 'inventory'; try --group-by dataset or a custom --group-regex)"
        )
    if n_frames >= 20 and n_groups > 0.5 * n_frames:
        warnings.append(
            f"{n_groups} groups for {n_frames} frames (most groups have 1-2 frames): the grouping probably keeps "
            "a per-frame part of the name, so frames of one video may land in both train and val"
        )
    return warnings


def split_groups(group_sizes: dict[str, int], *, val_frac: float = 0.2, seed: int = 0) -> dict[str, str]:
    """Seeded greedy assignment of WHOLE groups to 'train'/'val', targeting ``val_frac`` of the frames.

    Groups are visited in a seeded random order; a group goes to val if that brings the val frame count
    closer to the target, otherwise to train. Both splits always get at least one group.
    """
    if not 0.0 < val_frac < 1.0:
        raise DataError("--val-frac must be between 0 and 1")
    if len(group_sizes) < 2:
        raise DataError(
            f"need at least 2 groups (source videos) for a train/val split, found {len(group_sizes)}"
        )
    order = sorted(group_sizes)  # deterministic start (keys are hashed ids, so no names are involved)
    random.Random(seed).shuffle(order)
    target = val_frac * sum(group_sizes.values())
    assignment: dict[str, str] = {}
    n_val = 0
    for g in order:
        if abs(n_val + group_sizes[g] - target) < abs(n_val - target):
            assignment[g] = "val"
            n_val += group_sizes[g]
        else:
            assignment[g] = "train"
    for missing, donor in (("val", "train"), ("train", "val")):
        if missing not in assignment.values():
            smallest = min((g for g in order if assignment[g] == donor), key=lambda g: (group_sizes[g], g))
            assignment[smallest] = missing
    return assignment


def make_rows(frames: list[Frame], keys: list[str], split_of_group: dict[str, str] | str) -> list[SplitRow]:
    """Attach hashed ids and the split. ``split_of_group`` is a group-id -> split map or one fixed split."""
    rows = []
    for frame, key in zip(frames, keys, strict=True):
        gid = short_hash(key)
        split = split_of_group if isinstance(split_of_group, str) else split_of_group[gid]
        rows.append(SplitRow(frame=frame, frame_id=short_hash(frame.uid), group_id=gid, split=split))
    return rows


def count_test_overlap(rows: list[SplitRow]) -> int:
    """Number of test-set group ids that also occur in train/val (the same source video on both sides)."""
    pool = {r.group_id for r in rows if r.split != "test"}
    return len(pool & {r.group_id for r in rows if r.split == "test"})


def check_test_overlap(rows: list[SplitRow], *, allow: bool = False) -> int:
    """DataError if a test group also occurs in train/val (leakage into the selection), unless ``allow``.
    Returns the overlap count. Raised before anything is written."""
    overlap = count_test_overlap(rows)
    if overlap and not allow:
        raise DataError(
            f"{overlap} test-set group(s) (source videos) also occur in train/val: the test set must come from "
            "other videos. Check the grouping ('inventory'); pass --allow-test-overlap only if this is known "
            "and accepted (it is recorded in the summary)"
        )
    return overlap


def check_unique(rows: list[SplitRow]) -> None:
    dupes = len(rows) - len({r.frame_id for r in rows})
    if dupes:
        raise DataError(f"{dupes} frame id collisions (duplicate source frames?)")


def write_split_csv(path: Path, rows: list[SplitRow]) -> str:
    """splits/split_v1.csv (git-ignored): hashed frame id, hashed group id, split. Returns its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (SPLITS.index(r.split), r.group_id, r.frame_id))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame_id", "group_id", "split"])
        writer.writerows([r.frame_id, r.group_id, r.split] for r in ordered)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def size_histogram(frames: list[Frame], top: int = 8) -> dict[str, int]:
    """'WxH' -> count for the most common sizes; the rest is summed under 'other'."""
    counts = Counter(f"{f.width}x{f.height}" if f.width and f.height else "unknown" for f in frames)
    hist = dict(counts.most_common(top))
    rest = sum(counts.values()) - sum(hist.values())
    if rest:
        hist["other"] = rest
    return hist


def split_counts(rows: list[SplitRow]) -> dict[str, dict[str, Any]]:
    """Counts per split: frames, groups, instances, empty frames, image sizes. No names, no ids."""
    out: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        part = [r for r in rows if r.split == split]
        if not part:
            continue
        out[split] = {
            "frames": len(part),
            "groups": len({r.group_id for r in part}),
            "instances": sum(len(r.frame.polygons) for r in part),
            "empty_frames": sum(not r.frame.polygons for r in part),
            "image_sizes": size_histogram([r.frame for r in part]),
        }
    return out


def build_summary(
    rows: list[SplitRow],
    *,
    split_file: str,
    split_sha256: str,
    seed: int,
    val_frac: float,
    group_by: str,
    group_regex: str,
    source_format: str,
    conversion: dict[str, int],
    warnings: list[str],
    allow_test_overlap: bool = False,
) -> dict[str, Any]:
    """results/data_summary.json: safe to commit (counts, file hashes, settings; no names, ids or paths)."""
    counts = split_counts(rows)
    n_train, n_val = counts.get("train", {}).get("frames", 0), counts.get("val", {}).get("frames", 0)
    overlap = check_test_overlap(rows, allow=allow_test_overlap)
    if overlap:
        warnings = [
            *warnings,
            f"{overlap} test-set groups have the same group id as train/val groups (allowed explicitly)",
        ]
    return {
        "schema": "data_summary/1",
        "source_format": source_format,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "split_by": "source video (group)",
        "group_by": group_by,
        "group_regex": group_regex if group_by == "regex" else None,
        "seed": seed,
        "val_frac_target": val_frac,
        "val_frac_actual": round(n_val / (n_train + n_val), 4) if n_train + n_val else None,
        "splits": counts,
        "test_groups_also_in_train_val": overlap,
        "test_overlap_allowed": allow_test_overlap,
        "split_file": split_file,
        "split_file_sha256": split_sha256,
        "conversion": dict(sorted(conversion.items())),
        "warnings": warnings,
    }
