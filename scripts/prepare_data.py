"""Prepare the cilia dataset. Prints STRUCTURE AND COUNTS ONLY - never file, folder, dataset or video names.

    python scripts/prepare_data.py inventory <root>
    python scripts/prepare_data.py convert --src <root> --out <dir> [--format auto|supervisely|yolo]
        [--test-src <root> | --test-frac 0.2] [--group-regex RE | --group-by dataset] [--val-frac 0.2]
        [--seed 0] [--class-map 'cilia=0,other=drop'] [--allow-test-overlap] [--overwrite]
    python scripts/prepare_data.py dedup --dataset <dir>

convert writes <out>/images|labels/{train,val[,test]}, <out>/data.yaml (no test key), <out>/data_test.yaml
(only with a test split), splits/split_v1.csv (git-ignored, hashed ids) and results/data_summary.json (counts
only, safe to commit). dedup adds near-duplicate counts to results/data_summary.json.
<out> must lie OUTSIDE this repository (the images are patient data).

Test split (recorded as test_source in the split CSV and the summary):
  --test-src <root>  external test set ('external'). A test-set video that also occurs in train/val is an
                     error unless --allow-test-overlap (then it is recorded in the summary).
  --test-frac F      plan B without an external set ('held_out_groups'): WHOLE source recordings of --src,
                     about F of its frames (ties: balanced instances), are held out as the test split BEFORE
                     the train/val split.
--val-frac is a fraction of the frames of --src: train+val with --test-src (or without a test split), ALL
frames with --test-frac. Example: --test-frac 0.2 --val-frac 0.2 gives about 60/20/20 train/val/test.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cilia_agent.core.store import read_json, write_json  # noqa: E402
from cilia_agent.data.dedup import dedup_report  # noqa: E402
from cilia_agent.data.inventory import detect_format, format_report, inventory  # noqa: E402
from cilia_agent.data.split import (  # noqa: E402
    DEFAULT_GROUP_REGEX,
    SPLITS,
    assign_groups,
    build_summary,
    check_groups_disjoint,
    check_held_out_fracs,
    check_test_overlap,
    check_unique,
    compile_group_regex,
    group_warnings,
    make_rows,
    split_groups,
    split_with_held_out_test,
    write_split_csv,
)
from cilia_agent.data.supervisely import load_supervisely  # noqa: E402
from cilia_agent.data.yolo_dataset import (  # noqa: E402
    DataError,
    Frame,
    parse_class_map,
    prepare_output_dir,
    read_yolo_folder,
    short_hash,
    write_dataset,
)

DEFAULT_SPLIT_CSV = ROOT / "splits" / "split_v1.csv"
DEFAULT_SUMMARY = ROOT / "results" / "data_summary.json"


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


def _inside(path: Path, other: Path) -> bool:
    path, other = path.resolve(), other.resolve()
    return path == other or other in path.parents


def _display(path: Path) -> str:
    """Repo-relative path for files inside the repo; otherwise only the file name (no user paths)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def load_frames(
    src: Path, fmt: str, *, class_map, staging: Path, missing_labels: str
) -> tuple[list[Frame], Counter[str], str]:
    if not src.is_dir():
        raise DataError("a source root is not a folder")
    fmt = detect_format(src) if fmt == "auto" else fmt
    if fmt == "supervisely":
        frames, stats = load_supervisely(src, class_map=class_map, staging=staging)
    else:
        frames, stats = read_yolo_folder(src, class_map=class_map, missing_labels=missing_labels)
    if not frames:
        raise DataError(f"no annotated frames found in a source root (format: {fmt})")
    return frames, stats, fmt


def cmd_inventory(args: argparse.Namespace) -> None:
    report = inventory(Path(args.root))
    print(format_report(report))
    if args.json:
        write_json(Path(args.json), report)


def cmd_convert(args: argparse.Namespace) -> None:
    src, out = Path(args.src), Path(args.out)
    test_src = Path(args.test_src) if args.test_src else None
    if _inside(out, ROOT) or _inside(ROOT, out):  # patient images must never land in the git tree
        raise DataError("--out must be outside this repository (the converted images are patient data)")
    for source in (src, test_src):
        if source is not None and (_inside(out, source) or _inside(source, out)):
            raise DataError("--out must not be inside a source root (or contain it)")
    held_out = args.test_frac is not None
    if held_out:  # argument errors before the output folder is touched
        if args.allow_test_overlap:
            raise DataError(
                "--allow-test-overlap applies to --test-src only (held-out test groups never overlap)"
            )
        check_held_out_fracs(args.test_frac, args.val_frac)
    test_source = "held_out_groups" if held_out else "external" if test_src is not None else None
    class_map = parse_class_map(args.class_map)
    regex = compile_group_regex(args.group_regex)
    prepare_output_dir(out, overwrite=args.overwrite)
    staging = out / "_staging"  # frames extracted from videos; removed at the end
    try:
        frames, stats, fmt = load_frames(
            src,
            args.format,
            class_map=class_map,
            staging=staging / "pool",
            missing_labels=args.missing_labels,
        )
        keys = assign_groups(frames, by=args.group_by, regex=regex, strict=True)
        warnings = group_warnings(len(set(keys)), len(frames))
        group_frames = Counter(short_hash(k) for k in keys)
        if held_out:  # test groups first, then train/val from the rest (val_frac of ALL frames)
            group_instances: Counter[str] = Counter()
            for frame, key in zip(frames, keys, strict=True):
                group_instances[short_hash(key)] += len(frame.polygons)
            assignment = split_with_held_out_test(
                group_frames,
                group_instances,
                test_frac=args.test_frac,
                val_frac=args.val_frac,
                seed=args.seed,
            )
        else:
            assignment = split_groups(group_frames, val_frac=args.val_frac, seed=args.seed)
        rows = make_rows(frames, keys, assignment)
        if test_src is not None:
            test_frames, test_stats, _ = load_frames(
                test_src,
                args.test_format,
                class_map=class_map,
                staging=staging / "test",
                missing_labels=args.missing_labels,
            )
            for frame in test_frames:  # test uids live in their own namespace (no id clash with the pool)
                frame.uid = "test/" + frame.uid
            test_keys = assign_groups(test_frames, by=args.group_by, regex=regex, strict=False)
            rows += make_rows(test_frames, test_keys, "test")
            stats.update({f"test_{k}": v for k, v in test_stats.items()})
        check_unique(rows)  # the checks below run before anything is written
        check_groups_disjoint(rows, SPLITS if held_out else ("train", "val"))
        check_test_overlap(rows, allow=args.allow_test_overlap)
        stats.update(write_dataset(out, [(r.split, r.out_stem, r.frame) for r in rows]))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    split_csv = Path(args.split_csv)
    sha = write_split_csv(split_csv, rows, test_source=test_source)
    summary = build_summary(
        rows,
        split_sha256=sha,
        split_file=_display(split_csv),
        seed=args.seed,
        val_frac=args.val_frac,
        group_by=args.group_by,
        group_regex=regex.pattern,
        source_format=fmt,
        conversion=dict(+stats),  # unary + drops zero counters
        warnings=warnings,
        allow_test_overlap=args.allow_test_overlap,
        test_source=test_source,
        test_frac=args.test_frac,
    )
    write_json(Path(args.summary), summary)

    for w in summary["warnings"]:
        warn(w)
    print(f"format: {fmt}; group-by: {args.group_by}; seed: {args.seed}; test split: {test_source or 'none'}")
    fractions = f"val fraction: {summary['val_frac_actual']} of {summary['val_frac_of']}"
    if held_out:
        fractions += f"; test fraction: {summary['test_frac_actual']} of all frames"
    print(fractions)
    print(f"{'split':<6} {'frames':>7} {'share':>6} {'recordings':>10} {'instances':>10} {'empty':>6}")
    for split in SPLITS:
        c = summary["splits"].get(split)
        if c:
            print(
                f"{split:<6} {c['frames']:>7} {summary['frame_fractions'][split]:>6.3f} {c['groups']:>10} "
                f"{c['instances']:>10} {c['empty_frames']:>6}"
            )
    print("conversion counts:", ", ".join(f"{k}={v}" for k, v in summary["conversion"].items()) or "-")
    print(
        f"wrote <out>/data.yaml (no test key){' and <out>/data_test.yaml' if 'test' in summary['splits'] else ''}"
    )
    print(f"wrote {_display(split_csv)} (sha256 {sha[:12]}) and {_display(Path(args.summary))}")


def cmd_dedup(args: argparse.Namespace) -> None:
    dataset = Path(args.dataset)
    if not (dataset / "images" / "train").is_dir():
        raise DataError("--dataset must be a folder written by 'convert' (with images/train)")
    report = dedup_report(dataset)
    print(format_report(report))
    summary_path = Path(args.summary)
    if summary_path.exists():
        summary = read_json(summary_path)
        summary["dedup"] = report
        write_json(summary_path, summary)
        print(f"added dedup counts to {_display(summary_path)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--debug", action="store_true", help="show full tracebacks (may contain file names)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("inventory", help="print structure and counts of an export (no names)")
    p.add_argument("root")
    p.add_argument("--json", help="also save the report as JSON")
    p.set_defaults(func=cmd_inventory)

    p = sub.add_parser("convert", help="convert to an anonymised YOLO-seg dataset split by source video")
    p.add_argument("--src", required=True)
    p.add_argument("--format", choices=["auto", "supervisely", "yolo"], default="auto")
    p.add_argument("--out", required=True)
    test = p.add_mutually_exclusive_group()
    test.add_argument("--test-src", help="external test set root (labelled for evaluation only)")
    test.add_argument(
        "--test-frac",
        type=float,
        default=None,
        help="no external test set: hold out whole source recordings, about this fraction of all frames, "
        "as the test split (before the train/val split)",
    )
    p.add_argument("--test-format", choices=["auto", "supervisely", "yolo"], default="auto")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--group-regex", default=None, help=f"default: {DEFAULT_GROUP_REGEX}")
    group.add_argument("--group-by", choices=["regex", "dataset"], default="regex")
    p.add_argument(
        "--val-frac",
        type=float,
        default=0.2,
        help="val fraction of the frames of --src (with --test-frac: of ALL frames, test included)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--class-map", help="e.g. 'cilia=0,debris=drop' (default: every class -> 0 'cilia')")
    p.add_argument(
        "--missing-labels",
        choices=["skip", "empty"],
        default="skip",
        help="YOLO input: image without a label file = not annotated (skip) or background (empty)",
    )
    p.add_argument(
        "--allow-test-overlap",
        action="store_true",
        help="accept test-set videos that also occur in train/val (recorded; default: error)",
    )
    p.add_argument("--split-csv", default=str(DEFAULT_SPLIT_CSV))
    p.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    p.add_argument("--overwrite", action="store_true", help="replace existing <out>/images and <out>/labels")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("dedup", help="perceptual-hash near-duplicate counts between splits")
    p.add_argument("--dataset", required=True)
    p.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    p.set_defaults(func=cmd_dedup)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except DataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        if args.debug:
            raise
        # Library messages often embed file paths, so only the type is shown by default.
        print(
            f"error: unexpected {type(e).__name__}; rerun with --debug locally (do not share the traceback: "
            "it may contain file names)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
