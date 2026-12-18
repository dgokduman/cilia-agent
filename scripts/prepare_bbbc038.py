"""Prepare BBBC038v1 (2018 Data Science Bowl stage 1 nuclei, CC0) as an Ultralytics YOLO-seg dataset.

    python -I scripts/prepare_bbbc038.py [--download] [--root ~/datasets/bbbc038] [--out <root>/yolo_v1]
        [--seed 0] [--val-frac 0.2] [--simplify-eps 0] [--split-csv splits/bbbc038_split_v1.csv]
        [--summary results/bbbc038/data_summary.json]

Writes <out>/images|labels/{train,val,test}, <out>/data.yaml (train/val only, NO test key), <out>/data_test.yaml
(adds test: images/test - use only after selections are frozen), the committed split file
splits/bbbc038_split_v1.csv (image_id, group_id, modality, split; the 65 stage1_test rows carry group_id "test"
because the challenge fixed that set and it is never re-split) and results/bbbc038/data_summary.json (the cilia summary lives in results/data_summary.json).

WHY ``-I``: the downloaded files are untrusted data; isolated mode keeps the interpreter from importing anything
from the current or script directory or from PYTHONPATH. This script adds only the repo's ``src`` to sys.path.
Re-running is safe: outputs are deterministic and identical files are left untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cilia_agent.data.bbbc038 import (  # noqa: E402
    MODALITIES,
    DataError,
    DownloadError,
    download_all,
    prepare,
)

DEFAULT_ROOT = Path("~/datasets/bbbc038")
DEFAULT_SPLIT_CSV = ROOT / "splits" / "bbbc038_split_v1.csv"
DEFAULT_SUMMARY = ROOT / "results" / "bbbc038" / "data_summary.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT, help="dataset root (default ~/datasets/bbbc038)"
    )
    ap.add_argument("--out", type=Path, default=None, help="YOLO dataset folder (default <root>/yolo_v1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument(
        "--simplify-eps",
        type=float,
        default=0.0,
        help="Douglas-Peucker epsilon in px (default 0 = lossless contours; 0.5 costs ~1%% mean IoU)",
    )
    ap.add_argument(
        "--download", action="store_true", help="fetch + verify + extract the stage-1 files first"
    )
    ap.add_argument("--split-csv", type=Path, default=DEFAULT_SPLIT_CSV)
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return ap.parse_args(argv)


def print_summary(s: dict[str, Any]) -> None:
    print("\nBBBC038 stage 1 -> YOLO-seg")
    print(
        f"{'split':6s} {'images':>6s} {'groups':>6s} {'inst':>6s} {'med/img':>7s} {'max/img':>7s}  modality mix"
    )
    for name, d in s["splits"].items():
        mix = ", ".join(f"{m} {d['modality_mix'][m]}" for m in MODALITIES)
        ipi = d["instances_per_image"]
        print(
            f"{name:6s} {d['images']:6d} {str(d.get('groups', '-')):>6s} {d['instances']:6d} "
            f"{ipi['median'] or 0:7.0f} {ipi['max'] or 0:7.0f}  {mix}"
        )
    g, t = s["grouping"], s["test_overlap"]
    print(
        f"groups: {g['groups']} (largest {g['largest_group']}), near-dup pairs {g['near_duplicate_pairs']}, "
        f"tile edges {g['tile_edges']}, layout conflicts {g['layout_conflicts']}"
    )
    fid = [s["splits"][k]["fidelity"] for k in s["splits"]]
    print(
        "fidelity: mean raster IoU "
        + ", ".join(f"{k} {f['raster_iou']['mean']}" for k, f in zip(s["splits"], fid, strict=True))
        + f"; degenerate skipped {sum(f['degenerate_skipped'] for f in fid)}"
    )
    print(
        f"test overlap (reported, not removed): {t['test_images_near_duplicating_train']} test images near-duplicate"
        f" train images, {t['test_images_adjacent_to_train_tiles']} test images are tile neighbours of train images"
    )
    print(s["ultralytics_max_det_note"])
    print(f"split: {s['split_csv']} sha256 {s['split_csv_sha256'][:16]}...  dataset: {s['yolo_dataset']}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    out = (args.out.expanduser() if args.out else root / "yolo_v1").resolve()
    try:
        if args.download:
            for name, status in download_all(root).items():
                print(f"  {name}: {status}")
        summary = prepare(
            root,
            out,
            split_csv=args.split_csv.resolve(),
            summary_path=args.summary.resolve(),
            seed=args.seed,
            val_frac=args.val_frac,
            simplify_eps=args.simplify_eps,
            repo_root=ROOT,
        )
    except (DataError, DownloadError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
