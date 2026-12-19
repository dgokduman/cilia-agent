#!/usr/bin/env python
"""Mask visualisation + per-image error analysis for YOLO-seg checkpoints (CPU only, train/val only).

For every model and every evaluated image: predict (Ultralytics, ``retina_masks=True``, ``device='cpu'``),
rasterise ``r.masks.xy`` and the YOLO GT polygons at the ORIGINAL image size, match instances at mask IoU >= 0.5
and compute counts, P/R/F1, union-mask pixel IoU / Dice, matched mean IoU and per-size-bucket recall
(see ``mask_viz_lib`` for every convention). Renders one 4-tile panel per sampled image and model, a contact
sheet per model, a local ``index.html``, ``manifest.json``, ``metrics_per_image.csv`` and ``summary.json``.

Sampling (pre-declared, seeded): ``--n 16 --seed 0`` draws a group-balanced sample (round-robin over the
``g<group>`` ids, group order and within-group order shuffled with the seed); ``--extremes 2`` then adds the 2
highest- and 2 lowest-pixel-IoU images of the FIRST model (``--extremes-model`` overrides) that are not yet
sampled; images with neither GT nor prediction (IoU 1 by convention) are not eligible. All models see the
same images. ``--n all`` evaluates every image of the split; panels are then made
for the ``--panel-n`` sample + extremes only, unless ``--panels-all``.

Model order (the first one picks the extremes): ``--weights`` (CLI order), then ``--from-selections`` (file
order), then ``--demo-perturbed-gt``.

Privacy: the held-out test split is refused; all outputs go to a private folder outside the repository
(default ``~/cilia_private/visualizations/<run_name>/``); stdout gets only the aggregate per-model table; the
optional ``--repo-summary`` copy contains aggregates only (checked: no image stem appears in it).

Examples::

    OMP_NUM_THREADS=2 nice -n 19 .venv/bin/python scripts/visualize_predictions.py \\
        --from-selections results/main_v1/selections.json --campaign-dir campaigns/main_v1 \\
        --split val --n 16 --seed 0 --extremes 2 --run-name main_v1_val
    .venv/bin/python scripts/visualize_predictions.py --dataset ~/datasets/bbbc038/yolo_v1 --split val \\
        --demo-perturbed-gt --n 6 --run-name bbbc038_demo
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# CPU-contention guard (a training campaign may share the machine): small BLAS/OpenMP pools before numpy/cv2/torch
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mask_viz_lib as mv  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path("~/datasets/cilia/yolo_v1")
PRIVATE_ROOT = Path("~/cilia_private/visualizations")
ALLOWED_SPLITS = ("train", "val")
DEMO_LABEL = "demo_perturbed_gt"


class Refused(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"refused: {msg}")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------- args
def _kv(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected LABEL=VALUE")
    k, v = text.split("=", 1)
    if not k.strip():
        raise argparse.ArgumentTypeError("empty label")
    return k.strip(), v.strip()


def _csv_list(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET, help="YOLO-seg dataset root (images/, labels/)"
    )
    ap.add_argument("--split", default="val", help="train or val (test is always refused)")
    g = ap.add_argument_group("models")
    g.add_argument("--from-selections", type=Path, help="selections.json of a finished experiment")
    g.add_argument(
        "--campaign-dir", type=Path, help="campaign dir the selections' weights_path is relative to"
    )
    g.add_argument("--methods", type=_csv_list, help="comma list filter for --from-selections")
    g.add_argument("--repeats", type=_csv_list, help="comma list filter for --from-selections (e.g. 0,2)")
    g.add_argument("--weights", type=_kv, action="append", default=[], metavar="LABEL=PATH")
    g.add_argument("--imgsz-for", type=_kv, action="append", default=[], metavar="LABEL=INT")
    g.add_argument(
        "--historical",
        action="append",
        default=[],
        metavar="LABEL",
        help="mark a model as historical / likely leak in all outputs",
    )
    g.add_argument("--demo-perturbed-gt", action="store_true", help="add a fake model: perturbed GT polygons")
    g.add_argument("--demo-seed", type=int, default=0)
    s = ap.add_argument_group("sampling")
    s.add_argument("--n", default="16", help="sample size or 'all'")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--extremes", type=int, default=2, help="k best + k worst pixel-IoU images of the first model"
    )
    s.add_argument("--extremes-model", help="label of the model that picks the extremes (default: first)")
    s.add_argument("--panel-n", type=int, default=16, help="panel sample size with --n all")
    s.add_argument("--panels-all", action="store_true", help="with --n all: a panel for every image")
    s.add_argument("--no-panels", action="store_true", help="metrics only (no PNG/HTML rendering)")
    i = ap.add_argument_group("inference / metrics")
    i.add_argument("--conf", type=float, default=0.25)
    i.add_argument("--iou", type=float, default=0.7, help="NMS IoU")
    i.add_argument("--match-iou", type=float, default=0.5, help="instance matching threshold")
    i.add_argument(
        "--area-thresholds",
        help="fixed small/medium and medium/large pixel-area thresholds 'T1,T2' "
        "(default: terciles of the train-split GT instance areas)",
    )
    i.add_argument("--threads", type=int, default=2, help="torch / OpenCV CPU threads")
    i.add_argument("--show-conf", action="store_true", help="print confidences on the prediction tile")
    o = ap.add_argument_group("output")
    o.add_argument("--out", type=Path, help="output dir (default ~/cilia_private/visualizations/<run-name>)")
    o.add_argument("--run-name", help="default: <dataset>_<split>_<UTC timestamp>")
    o.add_argument("--repo-summary", type=Path, help="also copy the aggregate summary.json (no names) here")
    return ap


def check_split(split: str, root: Path) -> str:
    s = split.strip().lower()
    if "test" in s:
        raise Refused("the held-out test split is never touched by this tool")
    if s not in ALLOWED_SPLITS:
        raise Refused(f"--split must be one of {ALLOWED_SPLITS}")
    root = root.expanduser().resolve()
    if "test" in root.name.lower():
        raise Refused("the dataset root looks like a test dataset (e.g. yolo_v1_testclean)")
    for d in (root / "images" / s, root / "labels" / s, root / "images" / "train", root / "labels" / "train"):
        if not d.exists():
            continue
        try:
            rel = d.resolve().relative_to(root)
        except ValueError:
            raise Refused("a split directory resolves outside the dataset root") from None
        if any("test" in part.lower() for part in rel.parts):
            raise Refused("a split directory resolves to a test directory")
    return s


def inside_repo(path: Path) -> bool:
    p = path.expanduser().resolve()
    r = REPO_ROOT.resolve()
    return p == r or r in p.parents


# ----------------------------------------------------------------------------------------------- models
@dataclass
class ModelSpec:
    label: str
    source: str  # selections | weights | demo
    weights_path: Path | None = None
    imgsz: int | None = None
    imgsz_source: str = ""
    expected_sha256: str | None = None
    sha256: str | None = None
    historical: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return mv.safe_label(self.label)

    def describe(self) -> dict:
        return {
            "label": self.label,
            "slug": self.slug,
            "source": self.source,
            "historical": self.historical,
            "imgsz": self.imgsz,
            "imgsz_source": self.imgsz_source,
            "weights_sha256": self.sha256,
            "sha256_verified_against_selections": (self.sha256 == self.expected_sha256)
            if self.expected_sha256
            else None,
            **self.meta,
        }


def collect_specs(args: argparse.Namespace) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    imgsz_for = {k: int(v) for k, v in args.imgsz_for}
    for label, path in args.weights:
        specs.append(
            ModelSpec(
                label=label,
                source="weights",
                weights_path=Path(path).expanduser(),
                imgsz=imgsz_for.get(label),
                imgsz_source="--imgsz-for" if label in imgsz_for else "",
            )
        )
    if args.from_selections:
        if not args.campaign_dir:
            raise SystemExit("--from-selections needs --campaign-dir")
        sel = json.loads(Path(args.from_selections).read_text())
        for s in sel["selections"]:
            if args.methods and s["method"] not in args.methods:
                continue
            if args.repeats and str(s["repeat"]) not in args.repeats:
                continue
            label = f"{s['method']}-r{s['repeat']}"
            imgsz = imgsz_for.get(label, int(s["config"]["imgsz"]))
            specs.append(
                ModelSpec(
                    label=label,
                    source="selections",
                    weights_path=Path(args.campaign_dir) / s["weights_path"],
                    imgsz=imgsz,
                    imgsz_source="--imgsz-for" if label in imgsz_for else "selections config.imgsz",
                    expected_sha256=s["weights_sha256"],
                    meta={
                        "method": s["method"],
                        "repeat": s["repeat"],
                        "kind": s.get("kind"),
                        "trial_id": s.get("trial_id"),
                        "config": s.get("config"),
                        "val_mask_map50_95": s.get("val_mask_map50_95"),
                        "weights_path_rel": s["weights_path"],
                    },
                )
            )
    if args.demo_perturbed_gt:
        specs.append(
            ModelSpec(
                label=DEMO_LABEL,
                source="demo",
                imgsz_source="n/a",
                meta={"demo_seed": args.demo_seed, "note": "perturbed GT, not a model"},
            )
        )
    labels = [s.label for s in specs]
    if len(set(labels)) != len(labels):
        raise SystemExit("duplicate model labels")
    if len({s.slug for s in specs}) != len(specs):
        raise SystemExit("model labels collide after sanitising")
    for h in args.historical:
        if h not in labels:
            raise SystemExit(f"--historical {h!r}: no such model label")
    for s in specs:
        s.historical = s.label in args.historical
    if not specs:
        raise SystemExit("no models: give --from-selections, --weights or --demo-perturbed-gt")
    return specs


def verify_weights(specs: list[ModelSpec]) -> None:
    for s in specs:
        if s.weights_path is None:
            continue
        if not s.weights_path.is_file():
            raise SystemExit(f"weights file missing for model {s.label}")
        s.sha256 = sha256_file(s.weights_path)
        if s.expected_sha256 and s.sha256 != s.expected_sha256:
            raise SystemExit(f"sha256 mismatch for model {s.label}: refusing to use it")


def cap_torch_threads(threads: int) -> None:
    """Called before any torch work: intra-op threads capped, a single inter-op thread."""
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set / parallel work already started in this process
        pass


def setup_ultralytics(threads: int):
    """Offline, private-settings Ultralytics (analytics off), CPU threads capped."""
    cap_torch_threads(threads)
    try:
        from cilia_agent.trainers.ultra_env import isolate_ultralytics

        isolate_ultralytics()
    except ImportError:  # pragma: no cover - package not installed: minimal equivalent
        os.environ["YOLO_OFFLINE"] = "1"
        os.environ.pop("ULTRALYTICS_API_KEY", None)
        from ultralytics.utils import SETTINGS

        SETTINGS.update({"sync": False})
    import torch
    import ultralytics

    torch.set_num_threads(threads)
    return {"ultralytics": ultralytics.__version__, "torch": torch.__version__}


class YoloPredictor:
    def __init__(self, spec: ModelSpec, conf: float, iou: float) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(spec.weights_path))
        if spec.imgsz is None:
            ov = getattr(self.model, "overrides", {}) or {}
            spec.imgsz = int(ov.get("imgsz") or 640)
            spec.imgsz_source = "checkpoint train_args" if ov.get("imgsz") else "default 640"
        self.imgsz, self.conf, self.iou = spec.imgsz, conf, iou

    def __call__(self, img_bgr: np.ndarray, gt_polys, idx: int):
        h, w = img_bgr.shape[:2]
        r = self.model.predict(
            img_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            retina_masks=True,
            device="cpu",
            verbose=False,
        )[0]
        assert tuple(r.orig_shape) == (h, w), "orig_shape differs from the image size"
        if r.masks is None or len(r.masks) == 0:
            return [], np.zeros(0, np.float32), None
        assert tuple(r.masks.data.shape[1:]) == (h, w), "retina masks are not at the original image size"
        polys = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in r.masks.xy]
        conf = r.boxes.conf.cpu().numpy().astype(np.float32)
        retina_union = r.masks.data.cpu().numpy().astype(bool).any(axis=0)
        return polys, conf, retina_union


class DemoPredictor:
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, img_bgr: np.ndarray, gt_polys, idx: int):
        h, w = img_bgr.shape[:2]
        rng = np.random.default_rng([self.seed, idx])
        polys, conf = mv.perturb_polygons(gt_polys, h, w, rng)
        return polys, conf, None


# ----------------------------------------------------------------------------------------------- data
@dataclass
class Split:
    root: Path
    split: str
    images: list[Path]
    stems: list[str]
    groups: list[str]

    def label_path(self, idx: int) -> Path:
        return self.root / "labels" / self.split / f"{self.stems[idx]}.txt"

    def load(self, idx: int) -> tuple[np.ndarray, list[np.ndarray]]:
        img = cv2.imread(str(self.images[idx]), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"could not read image index {idx}")
        h, w = img.shape[:2]
        return img, mv.read_gt(self.label_path(idx), w, h)


def load_split(root: Path, split: str) -> Split:
    imgs = mv.list_images(root / "images" / split)
    if not imgs:
        raise SystemExit(f"no images in split {split!r} of the dataset")
    stems = [p.stem for p in imgs]
    return Split(root, split, imgs, stems, [mv.group_of(s) for s in stems])


def train_area_terciles(root: Path) -> tuple[tuple[float, float], int]:
    from PIL import Image

    areas: list[int] = []
    for p in mv.list_images(root / "images" / "train"):
        lp = root / "labels" / "train" / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        with Image.open(p) as im:
            w, h = im.size
        for poly in mv.read_gt(lp, w, h):
            areas.append(mv.polygon_pixel_area(poly, h, w))
    return mv.area_terciles(areas), len(areas)


# ----------------------------------------------------------------------------------------------- core
def evaluate(split: Split, idx: int, pred_out, thresholds, match_iou: float):
    """``pred_out`` is a predictor or a cached (polys, conf, retina_union) tuple.
    -> (img_bgr, gt_masks, pred_masks, conf, metrics, matches, raw_prediction)"""
    img, gt_polys = split.load(idx)
    h, w = img.shape[:2]
    polys, conf, retina_union = pred_out(img, gt_polys, idx) if callable(pred_out) else pred_out
    gt = mv.rasterize_instances(gt_polys, h, w)
    pred = mv.rasterize_instances(polys, h, w)
    assert gt.shape[1:] == (h, w) and pred.shape[1:] == (h, w), "mask size must equal the image size"
    met, matches = mv.compute_image_metrics(gt, pred, thresholds, conf, thr=match_iou)
    if retina_union is not None:
        u = pred.any(axis=0) if len(pred) else np.zeros((h, w), bool)
        inter, uni = np.count_nonzero(u & retina_union), np.count_nonzero(u | retina_union)
        met["xy_vs_retina_union_iou"] = inter / uni if uni else 1.0
    else:
        met["xy_vs_retina_union_iou"] = float("nan")
    met["img_h"], met["img_w"] = h, w
    return img, gt, pred, conf, met, matches, (polys, conf, retina_union)


def by_method(specs: list[ModelSpec], summaries: dict[str, dict]) -> dict:
    out: dict[str, dict] = {}
    groups: dict[str, list[str]] = {}
    for s in specs:
        if "method" in s.meta:
            groups.setdefault(s.meta["method"], []).append(s.label)
    for meth, labels in groups.items():
        vals: dict[str, list[float]] = {}
        for lab in labels:
            sm = summaries[lab]
            row = {
                "pixel_iou_mean": sm["means"]["pixel_iou"],  # both-empty images count as 1.0 (see conventions)
                "pixel_iou_mean_gt_nonempty": sm["means_gt_nonempty"]["pixel_iou"],
                "pixel_iou_micro": sm["micro"]["pixel_iou"],
                "dice_mean": sm["means"]["dice"],
                "dice_micro": sm["micro"]["dice"],
                "matched_mean_iou": sm["means"]["matched_mean_iou"],
                "precision_micro": sm["micro"]["precision"],
                "recall_micro": sm["micro"]["recall"],
                "f1_micro": sm["micro"]["f1"],
                **{f"recall_{b}": sm["buckets"][b]["recall"] for b in mv.BUCKETS},
                "n_merged_pred_mean": sm["means"]["n_merged_pred"],
                "n_split_gt_mean": sm["means"]["n_split_gt"],
            }
            for k, v in row.items():
                vals.setdefault(k, []).append(v)
        out[meth] = {
            "labels": labels,
            "mean": {k: mv.nanmean(v) for k, v in vals.items()},
            "std": {
                k: (float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan")) for k, v in vals.items()
            },
        }
    return out


def _clean(obj):
    """JSON-safe: NaN -> None, numpy scalars -> python."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def assert_no_names(text: str, stems: list[str], groups: list[str]) -> None:
    """Aggregate files must not contain image stems or (hashed) recording/group ids."""
    if re.search(r"g[0-9A-Za-z]+_f[0-9A-Za-z]+", text):
        raise SystemExit("internal error: an image stem pattern would leak into an aggregate file")
    for s in stems:
        if len(s) >= 6 and s in text:
            raise SystemExit("internal error: an image stem would leak into an aggregate file")
    for g in set(groups):
        if len(g) >= 6 and g in text:
            raise SystemExit("internal error: a group id would leak into an aggregate file")


def prepare_out(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        if not (out / "manifest.json").is_file():
            raise SystemExit("output dir is not empty and is not a previous output of this tool")
        shutil.rmtree(out / "panels", ignore_errors=True)
        for p in out.glob("contact_*.png"):
            p.unlink()
    out.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> int:
    t_start, wall0 = utc_now(), time.time()
    args = build_parser().parse_args(argv)
    root = args.dataset.expanduser().resolve()
    split_name = check_split(args.split, root)
    n_all = str(args.n).strip().lower() == "all"
    n_sample = args.panel_n if n_all else int(args.n)
    if n_sample < 0 or args.extremes < 0:
        raise SystemExit("--n / --panel-n / --extremes must be >= 0")
    if args.panels_all and not n_all:
        raise SystemExit("--panels-all needs --n all")

    run_name = args.run_name or f"{root.parent.name}_{split_name}_{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}"
    out = (
        args.out.expanduser() if args.out else PRIVATE_ROOT.expanduser() / mv.safe_label(run_name)
    ).resolve()
    if inside_repo(out):
        raise Refused("outputs must go to a private folder outside the repository")
    if out == root or root in out.parents:
        raise Refused("outputs must not go inside the dataset (a later training run would pick up the panels)")
    if args.demo_perturbed_gt and "cilia" in str(root).lower():
        raise Refused("--demo-perturbed-gt is for the public BBBC038 data only; pass --dataset explicitly")
    if args.repo_summary is not None and args.repo_summary.suffix != ".json":
        raise SystemExit("--repo-summary must be a .json path")

    specs = collect_specs(args)
    split = load_split(root, split_name)
    if args.extremes_model and args.extremes_model not in [s.label for s in specs]:
        raise SystemExit("--extremes-model: no such model label")
    ext_spec = next(s for s in specs if s.label == (args.extremes_model or specs[0].label))

    if args.area_thresholds:
        t1, t2 = (float(x) for x in args.area_thresholds.split(","))
        thresholds, area_src, n_train_inst = (t1, t2), "fixed (--area-thresholds)", None
    else:
        thresholds, n_train_inst = train_area_terciles(root)
        area_src = "terciles of train-split GT instance pixel areas"
    if not thresholds[0] < thresholds[1]:
        raise SystemExit("area thresholds must be increasing")

    verify_weights(specs)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__}
    cv2.setNumThreads(args.threads)
    if any(s.source != "demo" for s in specs):
        versions.update(setup_ultralytics(args.threads))
    prepare_out(out)
    log(
        f"[viz] {len(specs)} model(s), split {split_name}: {len(split.images)} images in "
        f"{len(set(split.groups))} group(s); output in the private folder"
    )

    def make_predictor(spec: ModelSpec):
        return (
            DemoPredictor(spec.meta["demo_seed"])
            if spec.source == "demo"
            else YoloPredictor(spec, args.conf, args.iou)
        )

    # ---- sample + extremes
    sample = mv.group_balanced_sample(split.stems, n_sample, args.seed)
    reasons = {i: "sample" for i in sample}
    ext_cache: dict[int, tuple] = {}
    ext_scores: dict[int, float] = {}
    n_both_empty = 0
    high = low = []
    predictors: dict[str, object] = {}
    if args.extremes > 0 and len(sample) < len(split.images):
        predictors[ext_spec.label] = make_predictor(ext_spec)
        log(f"[viz] extremes pass: {ext_spec.label} on all {len(split.images)} images")
        for k, idx in enumerate(range(len(split.images))):
            *_, met, _m, raw = evaluate(split, idx, predictors[ext_spec.label], thresholds, args.match_iou)
            ext_cache[idx] = (raw, met)
            if met["n_gt"] + met["n_pred"] > 0:  # both empty = IoU 1 by convention: not informative
                ext_scores[idx] = met["pixel_iou"]
            else:
                n_both_empty += 1
            if (k + 1) % 50 == 0:
                log(f"[viz]   {k + 1}/{len(split.images)}")
        high, low = mv.select_extremes(ext_scores, sample, args.extremes)
        for i in high:
            reasons[i] = "extreme_high"
        for i in low:
            reasons[i] = "extreme_low"
    panel_set = list(range(len(split.images))) if args.panels_all else sample + high + low
    if args.no_panels:
        panel_set = []
    panel_lookup = set(panel_set)
    eval_set = list(range(len(split.images))) if n_all else sample + high + low
    eval_set = sorted(set(eval_set))

    # ---- evaluate all models
    rows: list[dict] = []
    summaries: dict[str, dict] = {}
    panels_html: dict[str, list[dict]] = {}
    model_stats: dict[str, dict] = {}
    for mi, spec in enumerate(specs):
        t0 = time.time()
        log(f"[viz] model {mi + 1}/{len(specs)}: {spec.label} ({len(eval_set)} images)")
        pred = predictors.pop(spec.label, None) or make_predictor(spec)
        mrows: list[dict] = []
        thumbs: list[np.ndarray] = []
        plist: list[dict] = []
        for k, idx in enumerate(eval_set):
            src = ext_cache[idx][0] if spec is ext_spec and idx in ext_cache else pred
            img, gt, pm, conf, met, matches, _raw = evaluate(split, idx, src, thresholds, args.match_iou)
            row = {
                "model": spec.label,
                "historical": spec.historical,
                "image_index": idx,
                "stem": split.stems[idx],
                "group": split.groups[idx],
                "reason": reasons.get(idx, ""),
                "in_panels": idx in panel_lookup,
                **met,
            }
            mrows.append(row)
            if idx in panel_lookup:
                title = f"{spec.label}   |   image #{idx}" + (f"  ({reasons[idx]})" if idx in reasons else "")
                sub = ""
                if spec.source == "demo":
                    sub = "DEMO: 'prediction' = perturbed ground truth (rendering check only)"
                elif spec.imgsz:
                    sub = f"imgsz {spec.imgsz}, conf {args.conf}, NMS IoU {args.iou}, retina masks, CPU"
                panel = mv.render_panel(
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    gt,
                    pm,
                    matches,
                    met,
                    title,
                    historical=spec.historical,
                    pred_conf=conf,
                    show_conf=args.show_conf,
                    subtitle=sub,
                )
                rel = f"panels/{spec.slug}/{idx:04d}.png"
                mv.save_png(out / rel, panel)
                tw = min(1200, panel.shape[1])
                thumbs.append(
                    cv2.resize(
                        panel, (tw, round(panel.shape[0] * tw / panel.shape[1])), interpolation=cv2.INTER_AREA
                    )
                )
                cap = (
                    f"#{idx} {reasons.get(idx, '')} | pixel IoU {mv._fmt(met['pixel_iou'])} | Dice "
                    f"{mv._fmt(met['dice'])} | GT {met['n_gt']} pred {met['n_pred']} TP {met['tp']} FP {met['fp']} FN {met['fn']}"
                )
                plist.append({"href": rel, "caption": cap})
            if (k + 1) % 50 == 0:
                log(f"[viz]   {k + 1}/{len(eval_set)}")
        summaries[spec.label] = mv.aggregate(mrows)
        chk = [r["xy_vs_retina_union_iou"] for r in mrows if not math.isnan(r["xy_vs_retina_union_iou"])]
        model_stats[spec.label] = {
            "seconds": round(time.time() - t0, 1),
            "xy_vs_retina_union_iou_mean": mv.nanmean(chk) if chk else float("nan"),
            "xy_vs_retina_union_iou_min": float(min(chk)) if chk else float("nan"),
            # r.masks.xy keeps external contours only: ring-shaped predicted masks get their hole filled
            "n_images_xy_vs_retina_lt_0.95": int(sum(c < 0.95 for c in chk)),
        }
        if thumbs:
            sm = summaries[spec.label]
            title = (
                f"{spec.label}{'  [HISTORICAL / likely leak]' if spec.historical else ''}  -  {len(thumbs)} panels  -  "
                f"mean pixel IoU {mv._fmt(sm['means']['pixel_iou'])} over {sm['n_images']} images"
            )
            mv.save_png(
                out / f"contact_{spec.slug}.png", mv.contact_sheet(thumbs, title, historical=spec.historical)
            )
        panels_html[spec.label] = plist
        rows.extend(mrows)
        del pred

    # ---- write outputs
    metric_keys = [
        k
        for k in rows[0]
        if k not in ("model", "historical", "image_index", "stem", "group", "reason", "in_panels")
    ]
    with open(out / "metrics_per_image.csv", "w", newline="") as f:
        wr = csv.writer(f)
        head = ["model", "historical", "image_index", "stem", "group", "reason", "in_panels", *metric_keys]
        wr.writerow(head)
        for r in rows:
            wr.writerow(
                [
                    (
                        ""
                        if isinstance(r[k], float) and math.isnan(r[k])
                        else (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                    )
                    for k in head
                ]
            )

    t_end = utc_now()
    common = {
        "dataset_name": root.parent.name,
        "dataset_variant": root.name,
        "split": split_name,
        "n_images_split": len(split.images),
        "n_groups_split": len(set(split.groups)),
        "evaluated_set": "all images of the split" if n_all else "group-balanced sample + extremes",
        "n_images_evaluated": len(eval_set),
        "sampling": {
            "n": "all" if n_all else n_sample,
            "panel_n": n_sample,
            "seed": args.seed,
            "extremes": args.extremes,
            "extremes_model": ext_spec.label,
            "procedure": "round-robin over groups (group order and within-group order shuffled with the seed); "
            "extremes = k highest / k lowest per-image pixel IoU of extremes_model among images not in the "
            "sample and not empty in both GT and prediction (ties by image index)",
            "n_both_empty_excluded_from_extremes": n_both_empty,
        },
        "inference": {
            "conf": args.conf,
            "nms_iou": args.iou,
            "retina_masks": True,
            "device": "cpu",
            "threads": args.threads,
            "masks_from": "r.masks.xy polygons rasterised with cv2.fillPoly",
        },
        "matching": {
            "iou_threshold": args.match_iou,
            "method": "Hungarian (scipy) max-cardinality one-to-one, ties by total IoU"
            if mv._lsa
            else "greedy by IoU",
        },
        "conventions": {
            "pixel_iou_dice": "union masks; 1.0 when GT and prediction are both empty",
            "means": "NaN-skipping means over evaluated images",
            "micro": "TP/FP/FN summed over evaluated images",
            "precision_no_pred": "undefined (skipped in means)",
            "recall_no_gt": "undefined (skipped in means)",
            "n_merged_pred": "preds covering >=50% of the area of >=2 GT instances",
            "n_split_gt": "GT instances with >=2 preds each lying >=50% inside it",
        },
        "area_buckets": {
            "source": area_src,
            "thresholds_px": list(thresholds),
            "n_train_instances": n_train_inst,
            "rule": "small < t1 <= medium < t2 <= large (GT instance pixel area at original size)",
        },
        "versions": versions,
    }
    summary = {
        "schema_version": 1,
        "tool": "scripts/visualize_predictions.py",
        "timestamp_utc": t_end,
        **common,
        "models": {
            s.label: {
                "historical": s.historical,
                "source": s.source,
                "imgsz": s.imgsz,
                "weights_sha256": s.sha256,
                **{
                    k: s.meta[k]
                    for k in ("method", "repeat", "kind", "trial_id", "config", "val_mask_map50_95")
                    if k in s.meta
                },
                **summaries[s.label],
            }
            for s in specs
        },
        "by_method": by_method(specs, summaries),
    }
    summary_text = json.dumps(_clean(summary), indent=1, allow_nan=False)
    assert_no_names(summary_text, split.stems, split.groups)
    (out / "summary.json").write_text(summary_text + "\n")

    manifest = {
        "schema_version": 1,
        "tool": "scripts/visualize_predictions.py",
        "timestamp_start_utc": t_start,
        "timestamp_end_utc": t_end,
        "wall_clock_seconds": round(time.time() - wall0, 1),
        "argv": sys.argv[1:] if argv is None else argv,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "dataset_root": str(root),
        **common,
        "models": [
            {
                **s.describe(),
                "weights_path": str(s.weights_path.resolve()) if s.weights_path else None,
                **model_stats[s.label],
            }
            for s in specs
        ],
        "images": [
            {
                "index": i,
                "stem": split.stems[i],
                "group": split.groups[i],
                "reason": reasons[i],
                "extremes_model_pixel_iou": ext_scores.get(i),
            }
            for i in sample + high + low
        ],
        "panel_indices": panel_set,
    }
    (out / "manifest.json").write_text(json.dumps(_clean(manifest), indent=1, allow_nan=False) + "\n")

    if not args.no_panels:
        notes = [
            f"split {split_name}, {len(eval_set)} evaluated images, conf {args.conf}, NMS IoU {args.iou}, "
            f"matching IoU >= {args.match_iou}; size buckets: {area_src} {tuple(round(t) for t in thresholds)} px.",
            "Panels: Original | GT (green) | Prediction (blue-purple) | Comparison (yellow overlap, red missed, "
            "magenta extra).",
        ]
        doc = mv.render_html(
            f"Mask visualisation - {run_name}", [s.describe() for s in specs], summaries, panels_html, notes
        )
        (out / "index.html").write_text(doc)

    if args.repo_summary is not None:
        dst = args.repo_summary.expanduser()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(summary_text + "\n")

    for line in mv.table_lines([(s.label, summaries[s.label], s.historical) for s in specs]):
        print(line)
    log(f"[viz] done: start {t_start}, end {t_end}, wall {time.time() - wall0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
