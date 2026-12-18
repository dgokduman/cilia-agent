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

Test split, two sources (``test_source`` in the split CSV and the summary):

* ``external`` (``--test-src``): frames from OTHER videos, labelled for evaluation only. A test group id that
  also occurs in train/val (the same video name) is an error (``check_test_overlap``) unless it is explicitly
  allowed (``--allow-test-overlap``), in which case the count is recorded in the summary.
* ``held_out_groups`` (``--test-frac F``, plan B when no external set exists): WHOLE source recordings of
  ``--src`` are held out as the test split BEFORE the train/val split (``hold_out_test_groups``), so a test
  recording can never also be in train/val.

``--val-frac`` is always a fraction of the frames of ``--src``: with ``--test-src`` that is train + val,
with ``--test-frac`` it is ALL frames (train + val + test), so ``--test-frac 0.2 --val-frac 0.2`` gives
about 60/20/20. Every recording lies in exactly one split (``check_groups_disjoint``).
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any

from .yolo_dataset import CLASS_NAMES, DataError, Frame, short_hash

# '<video>_frame_0012', '<video>-000123', '<video>_12', '<video> frame 7', '<video>.mp4_000012'
# -> group '<video>'. The group is matched lazily, so it stops at the LAST separator before the number.
DEFAULT_GROUP_REGEX = r"^(?P<group>.+?)(?:[ _.-]*frame[ _.-]*|[ _.-]+)\d+$"
SPLITS = ("train", "val", "test")
TEST_SOURCES = ("external", "held_out_groups")  # --test-src / --test-frac
MAX_MOVES_PER_STEP = 200_000  # held-out test local search: above this, single-group moves only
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


def check_held_out_fracs(test_frac: float, val_frac: float) -> None:
    """DataError unless 0 < test_frac, 0 < val_frac and test_frac + val_frac < 1 (both of ALL frames)."""
    if not 0.0 < test_frac < 1.0:
        raise DataError("--test-frac must be between 0 and 1")
    if not 0.0 < val_frac < 1.0:
        raise DataError("--val-frac must be between 0 and 1")
    if test_frac + val_frac >= 1.0:
        raise DataError("--test-frac + --val-frac must be below 1 (nothing would be left for train)")


def hold_out_test_groups(
    group_frames: Mapping[str, int],
    group_instances: Mapping[str, int],
    *,
    test_frac: float,
    seed: int = 0,
) -> set[str]:
    """Seeded choice of WHOLE groups for a held-out test split (plan B: no external test set).

    1. Greedy start, the same rule as ``split_groups``: groups are visited in a seeded random order and a
       group joins test if that brings the test frame count closer to ``test_frac`` of all frames.
    2. Local search: while a move of up to two groups out of and up to two groups into the test split (e.g.
       one long recording for two short ones) lowers the key ``(|test frames - target frames|, |test
       instances - target instances|)`` (compared lexicographically), the best such move is applied. The
       frame fraction therefore comes first; among equally close frame counts the test instance count
       closest to ``test_frac`` of all instances wins. If a step would try more than ``MAX_MOVES_PER_STEP``
       moves (about 70+ groups), only moves of one group out and/or one group in are tried.

    Test gets at least one group and leaves at least two for the train/val split. Deterministic for a seed:
    distances are exact integers (scaled by the denominator of ``test_frac``) and ties keep the seeded order.
    """
    if not 0.0 < test_frac < 1.0:
        raise DataError("--test-frac must be between 0 and 1")
    if len(group_frames) < 3:
        raise DataError(
            f"need at least 3 groups (source videos) for a train/val/test split, found {len(group_frames)}"
        )
    order = sorted(group_frames)  # hashed ids only
    random.Random(seed).shuffle(order)
    frames = {g: group_frames[g] for g in order}
    inst = {g: group_instances.get(g, 0) for g in order}
    frac = Fraction(str(test_frac))  # 0.2 -> exactly 1/5
    num, den = frac.numerator, frac.denominator
    target_f, target_i = num * sum(frames.values()), num * sum(inst.values())  # x den

    def key(n_frames: int, n_inst: int) -> tuple[int, int]:  # den * |count - test_frac * total|
        return abs(den * n_frames - target_f), abs(den * n_inst - target_i)

    test: list[str] = []
    n_f = n_i = 0
    for g in order:  # 1. greedy start
        if key(n_f + frames[g], 0)[0] < key(n_f, 0)[0]:
            test.append(g)
            n_f, n_i = n_f + frames[g], n_i + inst[g]
    if not test:  # every group alone overshoots: take the closest one
        test.append(min(order, key=lambda g: key(frames[g], inst[g])))
        n_f, n_i = frames[test[0]], inst[test[0]]
    while len(order) - len(test) < 2:  # keep two groups for train/val
        g = test.pop()
        n_f, n_i = n_f - frames[g], n_i - inst[g]

    def options(groups: list[str], size: int) -> list[tuple[tuple[str, ...], int, int]]:
        combos = [c for k in range(size + 1) for c in combinations(groups, k)]
        return [(c, sum(frames[g] for g in c), sum(inst[g] for g in c)) for c in combos]

    while True:  # 2. local search, best improvement; ties keep the seeded order
        chosen = set(test)
        rest = [g for g in order if g not in chosen]
        n_moves = sum(comb(len(test), k) for k in range(3)) * sum(comb(len(rest), k) for k in range(3))
        size = 2 if n_moves <= MAX_MOVES_PER_STEP else 1
        best, best_key = None, key(n_f, n_i)
        ins = options(rest, size)
        for out_c, out_f, out_i in options(test, size):
            for in_c, in_f, in_i in ins:
                n_test = len(test) - len(out_c) + len(in_c)
                if n_test < 1 or len(order) - n_test < 2:
                    continue
                k = key(n_f - out_f + in_f, n_i - out_i + in_i)
                if k < best_key:
                    best, best_key = (out_c, in_c, n_f - out_f + in_f, n_i - out_i + in_i), k
        if best is None:
            break
        out_c, in_c, n_f, n_i = best
        test = [g for g in test if g not in out_c] + list(in_c)
    return set(test)


def split_with_held_out_test(
    group_frames: Mapping[str, int],
    group_instances: Mapping[str, int],
    *,
    test_frac: float,
    val_frac: float = 0.2,
    seed: int = 0,
) -> dict[str, str]:
    """group id -> 'train' | 'val' | 'test'. Test groups are held out first (``hold_out_test_groups``); the
    remaining groups are split by ``split_groups``, with ``val_frac`` taken as a fraction of ALL frames
    (test included): ``test_frac=0.2, val_frac=0.2`` gives about 60/20/20."""
    check_held_out_fracs(test_frac, val_frac)
    test = hold_out_test_groups(group_frames, group_instances, test_frac=test_frac, seed=seed)
    pool = {g: n for g, n in group_frames.items() if g not in test}
    n_all, n_pool = sum(group_frames.values()), sum(pool.values())
    if val_frac * n_all >= n_pool:
        raise DataError("the held-out test split leaves too few frames for train/val; lower --test-frac")
    assignment = split_groups(pool, val_frac=val_frac * n_all / n_pool, seed=seed)
    assignment.update(dict.fromkeys(test, "test"))
    assert set(assignment) == set(group_frames) and not test & set(pool)  # one split per group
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


def check_groups_disjoint(rows: list[SplitRow], splits: Iterable[str] = SPLITS) -> None:
    """DataError if a group id (source recording) occurs in more than one of ``splits``. Train/val are
    always checked; the external test split is checked separately (``check_test_overlap``), because an
    overlap there can be allowed explicitly. Raised before anything is written."""
    splits = tuple(splits)
    split_of: dict[str, str] = {}
    shared = {
        r.group_id for r in rows if r.split in splits and split_of.setdefault(r.group_id, r.split) != r.split
    }
    if shared:
        raise DataError(
            f"{len(shared)} group(s) (source videos) occur in more than one of the splits "
            f"{'/'.join(splits)}: every source recording must lie in exactly one split"
        )


def check_unique(rows: list[SplitRow]) -> None:
    dupes = len(rows) - len({r.frame_id for r in rows})
    if dupes:
        raise DataError(f"{dupes} frame id collisions (duplicate source frames?)")


def write_split_csv(path: Path, rows: list[SplitRow], *, test_source: str | None = None) -> str:
    """splits/split_v1.csv (git-ignored): hashed frame id, hashed group id, split and, on test rows, the
    test source ('external' or 'held_out_groups'; empty on train/val rows). Returns its sha256."""
    if test_source not in (None, *TEST_SOURCES):
        raise ValueError(f"test_source must be one of {TEST_SOURCES} or None")
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (SPLITS.index(r.split), r.group_id, r.frame_id))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["frame_id", "group_id", "split", "test_source"])
        writer.writerows(
            [r.frame_id, r.group_id, r.split, (test_source or "") if r.split == "test" else ""]
            for r in ordered
        )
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
    """Counts per split: frames, groups (= source recordings), instances, empty frames, image sizes. No
    names, no ids."""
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
    test_source: str | None = None,
    test_frac: float | None = None,
) -> dict[str, Any]:
    """results/data_summary.json: safe to commit (counts, file hashes, settings; no names, ids or paths).

    ``test_source``: None (no test split), 'external' (--test-src) or 'held_out_groups' (--test-frac).
    ``val_frac_actual`` is relative to the frames of --src, like --val-frac: train + val for an external or
    no test set, all frames for held-out test groups. ``frame_fractions`` are always shares of all frames.
    """
    if test_source not in (None, *TEST_SOURCES):
        raise ValueError(f"test_source must be one of {TEST_SOURCES} or None")
    held_out = test_source == "held_out_groups"
    if held_out:
        check_groups_disjoint(rows)
    counts = split_counts(rows)
    frames = {s: c["frames"] for s, c in counts.items()}
    n_all, n_train_val = sum(frames.values()), frames.get("train", 0) + frames.get("val", 0)
    n_src = n_all if held_out else n_train_val  # --val-frac is a fraction of the frames of --src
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
        "test_source": test_source,
        "test_frac_target": test_frac if held_out else None,
        "test_frac_actual": round(frames.get("test", 0) / n_all, 4) if held_out and n_all else None,
        "val_frac_target": val_frac,
        "val_frac_of": "all frames (train+val+test)" if held_out else "train+val frames",
        "val_frac_actual": round(frames.get("val", 0) / n_src, 4) if n_src else None,
        "frame_fractions": {s: round(n / n_all, 4) for s, n in frames.items()} if n_all else {},
        "recordings_per_split": {s: c["groups"] for s, c in counts.items()},
        "splits": counts,
        "test_groups_also_in_train_val": overlap,
        "test_overlap_allowed": allow_test_overlap,
        "split_file": split_file,
        "split_file_sha256": split_sha256,
        "conversion": dict(sorted(conversion.items())),
        "warnings": warnings,
    }
