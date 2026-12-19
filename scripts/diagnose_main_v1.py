"""Diagnose why the main_v1 search did not reach the historical (earlier-study) scores. VALIDATION ONLY.

    python scripts/diagnose_main_v1.py curves        # learning curves of every trial (no torch)
    python scripts/diagnose_main_v1.py labels        # aggregate label checks of train/val (no torch)
    nice -n 19 python scripts/diagnose_main_v1.py val-selected   # CPU re-validation of the 18 selections
    nice -n 19 python -I scripts/diagnose_main_v1.py historical --zip <Cilia zip>   # best_99.pt, read-only
    python scripts/diagnose_main_v1.py summarize     # diagnostics.json (+ gap decomposition numbers)

Outputs go to results/exploratory_v1/diagnostics/ (aggregates only: no image names, recording ids or image
paths). The held-out test split is never read: every validation call uses data.yaml (train/val only) with
split='val', and the label checks read labels/train and labels/val only. Heavy subcommands run on the CPU with 2
threads and workers=0 (the GPU is reserved). Redirect their stdout/stderr to a private log: Ultralytics may
print dataset paths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "2"  # before numpy/torch are imported (GPU-cost pilots share this machine)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import diagnostics_lib as L  # noqa: E402

CAMPAIGN = ROOT / "campaigns" / "main_v1"
OUT = ROOT / "results" / "exploratory_v1" / "diagnostics"
DATA_YAML = Path.home() / "datasets" / "cilia" / "yolo_v1" / "data.yaml"
PRIVATE = Path.home() / "cilia_private"
# full digest as recorded in docs/PROTOCOL.md (change log, 2026-12-19)
HIST_SHA256 = "40c1061f7ccbc2b2c12ca5dae3eb57d824230e22856c0ed5bf25ccb774fd2357"
HIST_LABEL = "historical, likely trained on our frames (leak) - not comparable"
SEARCH_METHODS = ("llm_reflection", "llm_no_reflection", "random", "tpe")
REF_METHODS = ("ref_defaults", "ref_manual")
METHODS = SEARCH_METHODS + REF_METHODS

# Validated default categorical slots (dataviz skill reference palette, light surface), fixed order.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _json_default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


def _clean(o: Any) -> Any:
    """NaN/inf -> None recursively (strict JSON)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return _clean(o.item())
    return o


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=1, default=_json_default) + "\n", encoding="utf-8")


def guard_data_yaml(path: Path) -> Path:
    """Refuse anything but the train/val data.yaml (no test key)."""
    import yaml

    path = Path(path).expanduser().resolve()
    if "test" in path.name.lower() or "testclean" in str(path):
        raise SystemExit("refusing a test data yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "test" in cfg:
        raise SystemExit("data yaml has a test key; refusing")
    return path


# ----------------------------------------------------------------------------------------------------------
# curves


def iter_trials(campaign: Path):
    for method in METHODS:
        for rdir in sorted((campaign / method).glob("r*")):
            records = {}
            tj = rdir / "trials.jsonl"
            if tj.exists():
                for line in tj.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rec = json.loads(line)
                        records[rec["trial_id"]] = rec
            for tdir in sorted((rdir / "trials").glob("*")):
                if not (tdir / "train" / "results.csv").exists():
                    continue
                yield method, int(rdir.name[1:]), tdir, records.get(tdir.name)


def collect_curves(campaign: Path) -> tuple[list[dict], dict[str, dict[str, list[float]]]]:
    rows, curves = [], {}
    for method, repeat, tdir, rec in iter_trials(campaign):
        res = json.loads((tdir / "result.json").read_text(encoding="utf-8"))
        spec = json.loads((tdir / "spec.json").read_text(encoding="utf-8"))["train_kwargs"]
        cfg = rec["config"] if rec else {}
        cols = L.read_results_csv(tdir / "train" / "results.csv")
        s = L.curve_summary(cols, int(spec["epochs"]))
        r = res["result"]
        rows.append(
            {
                "method": method,
                "repeat": repeat,
                "trial_id": tdir.name,
                "is_reference": method in REF_METHODS,
                "model": Path(spec["model"]).stem,
                "imgsz": int(spec["imgsz"]),
                "epochs": int(spec["epochs"]),
                "lr0": float(spec["lr0"]),
                "optimizer": spec["optimizer"],
                "augmentation": cfg.get("augmentation_profile"),
                "mosaic": float(spec["mosaic"]),
                "status": r["status"],
                "gpu_seconds": r["gpu_seconds"],
                "reval_mask_map50_95": r["val_mask_map50_95"],
                "reval_mask_map50": r["val_mask_map50"],
                "reval_box_map50_95": r["val_box_map50_95"],
                **s,
            }
        )
        curves[tdir.name] = {k: cols[k] for k in (L.MASK_MAP, L.MASK_MAP50, "train/seg_loss", "val/seg_loss")}
    return rows, curves


def _agg(rows: list[dict], key) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(key(r))].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        import numpy as np

        def mean(k, rs=rs):
            v = [x[k] for x in rs if x[k] is not None and math.isfinite(x[k])]
            return float(np.mean(v)) if v else None

        out[g] = {
            "n": len(rs),
            "frac_still_improving": sum(x["still_improving"] for x in rs) / len(rs),
            "frac_overfitting": sum(x["overfitting"] for x in rs) / len(rs),
            "frac_loss_divergence": sum(x["loss_divergence"] for x in rs) / len(rs),
            "mean_gain_last_third_mask_map50_95": mean("gain_last_third"),
            "mean_gain_last_third_mask_map50": mean("gain_last_third_map50"),
            "mean_slope_window": mean("slope_window"),
            "mean_slope_last5": mean("slope_last5"),
            "mean_best_epoch_frac": mean("best_epoch_frac"),
            "mean_reval_mask_map50_95": mean("reval_mask_map50_95"),
            "mean_reval_mask_map50": mean("reval_mask_map50"),
            "mean_final_mask_map50_95": mean("mask_map50_95_final"),
            "mean_final_mask_map50": mean("mask_map50_final"),
            "mean_best_mask_map50_95": mean("mask_map50_95_best"),
            "mean_val_seg_loss_rise_from_min": mean("val_seg_loss_rise_from_min"),
        }
    return out


def factor_regression(rows: list[dict], target: str) -> dict[str, Any]:
    """OLS of a score on dummy-coded search factors (search trials only, completed). Baselines: yolov8n-seg,
    512, 10 epochs, lr0 3e-4, light. Coefficients are adjusted marginal effects with classical SEs."""
    import numpy as np

    levels = {
        "model": ["yolov8n-seg", "yolov8s-seg"],
        "imgsz": [512, 640],
        "epochs": [10, 20, 30],
        "lr0": [0.0003, 0.001, 0.003],
        "augmentation": ["light", "default", "heavy"],
    }
    data = [r for r in rows if not r["is_reference"] and r["status"] == "completed" and r[target] is not None]
    names = ["intercept"] + [f"{f}={lv}" for f, lvs in levels.items() for lv in lvs[1:]]
    X = np.array([[1.0] + [float(r[f] == lv) for f, lvs in levels.items() for lv in lvs[1:]] for r in data])
    y = np.array([r[target] for r in data])
    if len(y) <= X.shape[1] + 1:
        return {"target": target, "n": len(y), "skipped": "too few completed search trials"}
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    sigma2 = float(resid @ resid / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    return {
        "target": target,
        "n": len(y),
        "residual_sd": math.sqrt(sigma2),
        "r2": float(1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))),
        "coef": {n: {"est": float(b), "se": float(s)} for n, b, s in zip(names, beta, se, strict=True)},
        "levels_counts": {
            f: {str(lv): sum(r[f] == lv for r in data) for lv in lvs} for f, lvs in levels.items()
        },
    }


def matched_epoch_pairs(rows: list[dict]) -> list[dict]:
    """Search trials and references that differ ONLY in epochs (same model/imgsz/lr0/augmentation/optimizer)."""
    import numpy as np

    by_cfg: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["status"] != "completed":
            continue
        key = (r["model"], r["imgsz"], r["lr0"], r["augmentation"], r["optimizer"])
        by_cfg[key][r["epochs"]].append((r["reval_mask_map50_95"], r["reval_mask_map50"]))
    out = []
    for key, eps in by_cfg.items():
        if len(eps) < 2:
            continue
        out.append(
            {
                "model": key[0], "imgsz": key[1], "lr0": key[2], "augmentation": key[3], "optimizer": key[4],
                "by_epochs": {
                    str(e): {"n": len(v), "mean_mask_map50_95": float(np.mean([a for a, _ in v])),
                             "mean_mask_map50": float(np.mean([b for _, b in v]))}
                    for e, v in sorted(eps.items())
                },
            }
        )
    return out


def replicate_noise(rows: list[dict]) -> dict[str, Any]:
    """Pooled SD of the selection score over trials with identical config (different seeds / methods)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["status"] == "completed":
            groups[(r["model"], r["imgsz"], r["epochs"], r["lr0"], r["augmentation"], r["optimizer"])].append(r)
    out: dict[str, Any] = {"note": "identical configs, different seeds/methods"}
    for k in ("reval_mask_map50_95", "reval_mask_map50"):
        ss, dof = 0.0, 0
        for rs in groups.values():
            if len(rs) >= 2:
                v = [r[k] for r in rs]
                mu = sum(v) / len(v)
                ss += sum((x - mu) ** 2 for x in v)
                dof += len(v) - 1
        out[f"pooled_sd_{k}"] = math.sqrt(ss / dof) if dof else None
        out["dof"] = dof
    out["n_configs_replicated"] = sum(len(rs) >= 2 for rs in groups.values())
    return out


def reference_vs_search(rows: list[dict]) -> dict[str, Any]:
    """The two 50-epoch references against search trials with the closest config at 20/30 epochs."""
    import numpy as np

    def stats(rs):
        a = [r["reval_mask_map50_95"] for r in rs]
        b = [r["reval_mask_map50"] for r in rs]
        return {"n": len(rs), "mean_mask_map50_95": float(np.mean(a)) if a else None,
                "sd_mask_map50_95": float(np.std(a, ddof=1)) if len(a) > 1 else None,
                "mean_mask_map50": float(np.mean(b)) if b else None}

    done = [r for r in rows if r["status"] == "completed"]
    out = {}
    for ref, aug, lrs in (("ref_manual", "light", (0.001,)), ("ref_defaults", "default", (0.001, 0.003))):
        out[ref] = {
            "reference_50ep": stats([r for r in done if r["method"] == ref]),
            "search_s640_same_aug_lr_20_30ep": stats(
                [r for r in done if not r["is_reference"] and r["model"] == "yolov8s-seg" and r["imgsz"] == 640
                 and r["augmentation"] == aug and r["lr0"] in lrs and r["epochs"] in (20, 30)]
            ),
            "search_lr0": list(lrs),
        }
    return out


def _end_labels(ax, ends: list[tuple[str, float, float]], gap_frac: float = 0.045) -> None:
    """Direct labels at line ends, pushed apart vertically so they never overlap."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = gap_frac * (hi - lo)
    placed: list[float] = []
    for label, x, y in sorted(ends, key=lambda e: e[2]):
        yy = max(y, placed[-1] + gap) if placed else y
        placed.append(yy)
        ax.annotate(label, (x, y), xytext=(x + 1.0, yy), textcoords="data", fontsize=7.5, color=TEXT,
                    va="center", arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.5) if abs(yy - y) > gap / 3 else None)


def plot_curves(rows, curves, out: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
    done = [r for r in rows if r["status"] == "completed"]
    groups = [
        ("search 10 ep", lambda r: not r["is_reference"] and r["epochs"] == 10),
        ("search 20 ep", lambda r: not r["is_reference"] and r["epochs"] == 20),
        ("search 30 ep", lambda r: not r["is_reference"] and r["epochs"] == 30),
        ("ref_defaults 50 ep", lambda r: r["method"] == "ref_defaults"),
        ("ref_manual 50 ep", lambda r: r["method"] == "ref_manual"),
    ]
    files = []

    # F1: mean curves by requested epochs
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, key, title in ((axes[0], L.MASK_MAP, "val mask mAP50-95"), (axes[1], L.MASK_MAP50, "val mask mAP50")):
        ends: list[tuple[str, float, float]] = []
        for (label, pred), color in zip(groups, SLOTS, strict=True):
            rs = [r for r in done if pred(r)]
            if not rs:
                continue
            arr = np.array([curves[r["trial_id"]][key] for r in rs], dtype=float)
            x = np.arange(1, arr.shape[1] + 1)
            mu = arr.mean(0)
            ax.fill_between(x, np.quantile(arr, 0.25, 0), np.quantile(arr, 0.75, 0), color=color, alpha=0.12, lw=0)
            ax.plot(x, mu, color=color, lw=2, label=f"{label} (n={len(rs)})")
            ends.append((label, x[-1], mu[-1]))
        _end_labels(ax, ends)
        ax.set_xlabel("epoch")
        ax.set_title(title + " (in-training validation)", color=TEXT, fontsize=9.5, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_xlim(0, 62)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Mean val curves by requested epochs (bands: IQR across trials; completed trials only)",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    f = out / "fig1_curves_by_epochs.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f.name)

    # F2: selection score vs epochs x model
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    rng = np.random.default_rng(0)
    series = [
        ("search yolov8n-seg", lambda r: not r["is_reference"] and r["model"] == "yolov8n-seg", SLOTS[0], "o", -0.9),
        ("search yolov8s-seg", lambda r: not r["is_reference"] and r["model"] == "yolov8s-seg", SLOTS[1], "s", 0.9),
        ("50-ep references (s)", lambda r: r["is_reference"], SLOTS[2], "D", 0.0),
    ]
    for ax, key, title in ((axes[0], "reval_mask_map50_95", "mask mAP50-95"),
                           (axes[1], "reval_mask_map50", "mask mAP50")):
        for label, pred, color, marker, off in series:
            rs = [r for r in done if pred(r)]
            x = np.array([r["epochs"] for r in rs], float) + off + rng.uniform(-0.6, 0.6, len(rs))
            y = np.array([r[key] for r in rs], float)
            ax.scatter(x, y, s=28, color=color, marker=marker, edgecolor="white", lw=0.8, label=label, zorder=3)
            for e in sorted({r["epochs"] for r in rs}):
                ys = [r[key] for r in rs if r["epochs"] == e]
                ax.hlines(np.mean(ys), e + off - 1.2, e + off + 1.2, color=TEXT, lw=1.5, zorder=4)
        ax.set_xticks([10, 20, 30, 50])
        ax.set_xlabel("requested epochs (bar = mean)")
        ax.set_title(f"re-validated best.pt val {title}", color=TEXT, fontsize=9.5, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    f = out / "fig2_score_vs_epochs_model.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f.name)

    # F3: train vs val seg loss
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for ax, key, title in ((axes[0], "train/seg_loss", "train seg loss"), (axes[1], "val/seg_loss", "val seg loss")):
        ends = []
        for (label, pred), color in zip(groups, SLOTS, strict=True):
            rs = [r for r in done if pred(r)]
            if not rs:
                continue
            arr = np.array([curves[r["trial_id"]][key] for r in rs], dtype=float)
            x = np.arange(1, arr.shape[1] + 1)
            mu = arr.mean(0)
            ax.plot(x, mu, color=color, lw=2, label=label)
            ends.append((label, x[-1], mu[-1]))
        _end_labels(ax, ends)
        ax.set_xlabel("epoch")
        ax.set_title(title + " (mean over trials)", color=TEXT, fontsize=9.5, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_xlim(0, 62)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    f = out / "fig3_seg_loss_train_vs_val.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f.name)
    return files


def plot_factors(regs: dict[str, dict], out: Path) -> str | None:
    if any("skipped" in r for r in regs.values()):
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True, sharey=True)
    for ax, (target, title) in zip(axes, (("reval_mask_map50_95", "mask mAP50-95"),
                                          ("reval_mask_map50", "mask mAP50")), strict=True):
        coef = {k: v for k, v in regs[target]["coef"].items() if k != "intercept"}
        names = list(coef)[::-1]
        for i, n in enumerate(names):
            est, se = coef[n]["est"], coef[n]["se"]
            ax.errorbar(est, i, xerr=1.96 * se, fmt="o", color=SLOTS[0], ms=5, capsize=2, lw=1.5)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_xlabel(f"adjusted effect on val {title} (OLS, ±1.96 SE)")
        ax.set_title(f"{title}: n={regs[target]['n']}, resid SD={regs[target]['residual_sd']:.3f}",
                     color=TEXT, fontsize=9.5, loc="left")
        ax.grid(True, axis="x", color=GRID, lw=0.6)
    fig.suptitle("Search-factor effects vs baseline (n-seg, 512, 10 ep, lr0 3e-4, light); search trials only",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    f = out / "fig4_factor_effects.png"
    fig.savefig(f, dpi=150)
    plt.close(fig)
    return f.name


def cmd_curves(args) -> int:
    import csv

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = collect_curves(Path(args.campaign))
    with open(out / "trials_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()})
    search = [r for r in rows if not r["is_reference"]]
    complete = [r for r in rows if r["status"] == "completed"]
    regs = {t: factor_regression(rows, t) for t in ("reval_mask_map50_95", "reval_mask_map50")}
    figs = [f for f in plot_curves(rows, curves, out) + [plot_factors(regs, out)] if f]
    import numpy as np

    sel_gap = [r["mask_map50_95_best"] - r["mask_map_at_fitness84"] for r in complete]
    f83_vs_84 = [r["mask_map_at_fitness83"] - r["mask_map_at_fitness84"] for r in complete]
    summary = {
        "n_trials": len(rows),
        "n_search": len(search),
        "n_references": len(rows) - len(search),
        "n_truncated": sum(r["status"] != "completed" for r in rows),
        "definitions": {
            "window": "max(5, ceil(0.3*epochs)) last epochs",
            "still_improving": "OLS slope of mask mAP50-95 over the window > 0 with t >= 2 AND best epoch in last 20%",
            "overfitting": "val seg-loss slope > 0 (t >= 2) while train seg-loss falls in the window, OR final mask "
                           "mAP50-95 > 0.02 below the best which occurred before 80% of the run",
            "gain_last_third": "mean of last 3 epochs minus mean of the 3 epochs ending at 2/3 of the run",
            "reval": "re-validated best.pt score recorded by the campaign (selection score)",
        },
        "by_epochs": _agg(complete, lambda r: f"{'ref' if r['is_reference'] else 'search'}_{r['epochs']}"),
        "by_model": _agg([r for r in complete if not r["is_reference"]], lambda r: r["model"]),
        "by_lr0": _agg([r for r in complete if not r["is_reference"]], lambda r: r["lr0"]),
        "by_augmentation": _agg([r for r in complete if not r["is_reference"]], lambda r: r["augmentation"]),
        "by_imgsz": _agg([r for r in complete if not r["is_reference"]], lambda r: r["imgsz"]),
        "by_method": _agg(complete, lambda r: r["method"]),
        "factor_regression": regs,
        "matched_epoch_configs": matched_epoch_pairs(rows),
        "reference_vs_search": reference_vs_search(rows),
        "replicate_noise": replicate_noise(rows),
        "best_epoch_selection": {
            "mean_max_minus_at_fitness84": float(np.mean(sel_gap)),
            "mean_at_fitness83_minus_at_fitness84": float(np.mean(f83_vs_84)),
            "frac_fitness83_picks_other_epoch": float(
                np.mean([r["best_epoch_fitness83"] != r["best_epoch_fitness84"] for r in complete])),
            "note": "in-training val mask mAP50-95 at the epoch each fitness picks; 8.3.15 = sum over heads of "
                    "0.1*mAP50+0.9*mAP50-95, 8.4.239 = box+mask mAP50-95",
        },
        "epoch_to_epoch_noise": {
            "mean_abs_diff_consecutive_epochs_last_window_mask_map50_95": float(np.mean([
                np.mean(np.abs(np.diff(curves[r["trial_id"]][L.MASK_MAP][-r["window"]:]))) for r in complete])),
        },
        "top10_search_trials": [
            {k: r[k] for k in ("trial_id", "model", "imgsz", "epochs", "lr0", "augmentation",
                               "reval_mask_map50_95", "reval_mask_map50", "best_epoch", "still_improving")}
            for r in sorted(search, key=lambda r: -r["reval_mask_map50_95"])[:10]
        ],
        "figures": figs,
    }
    write_json(out / "curves_summary.json", summary)
    print(f"curves: {len(rows)} trials ({summary['n_search']} search, {summary['n_references']} reference, "
          f"{summary['n_truncated']} truncated); figures: {', '.join(figs)}")
    for g, a in summary["by_epochs"].items():
        print(f"  {g:<10} n={a['n']:>2} improving={a['frac_still_improving']:.2f} overfit={a['frac_overfitting']:.2f} "
              f"gain_last_third={a['mean_gain_last_third_mask_map50_95']:+.4f} (mAP50 "
              f"{a['mean_gain_last_third_mask_map50']:+.4f}) reval={a['mean_reval_mask_map50_95']:.4f}/"
              f"{a['mean_reval_mask_map50']:.4f}")
    return 0


# ----------------------------------------------------------------------------------------------------------
# validation (CPU)


def _cpu_env() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[k] = "2"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    try:
        os.nice(19)
    except OSError:
        pass


MAX_THREADS = 2


def _ultralytics(cache: Path):
    """torch capped at 2 intra-op / 1 inter-op threads BEFORE any torch work, then a private Ultralytics.

    Ultralytics' ``select_device`` calls ``torch.set_num_threads(min(8, cpus - 1))`` for cpu/mps, which would
    undo the cap (observed ~550 % CPU), so its NUM_THREADS is lowered and ``torch.set_num_threads`` is clamped.
    """
    import torch

    torch.set_num_threads(MAX_THREADS)
    torch.set_num_interop_threads(1)
    _orig = torch.set_num_threads
    torch.set_num_threads = lambda n: _orig(min(int(n), MAX_THREADS))  # clamp later calls (select_device)
    from cilia_agent.trainers.ultra_env import isolate_ultralytics  # read-only use of src

    isolate_ultralytics(cache)
    import ultralytics.utils.torch_utils as tu
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER

    tu.NUM_THREADS = MAX_THREADS
    LOGGER.setLevel("WARNING")
    return YOLO, torch


def run_val(YOLO, weights: Path, data_yaml: Path, imgsz: int, save_dir: Path, **extra) -> dict[str, Any]:
    seen: dict[str, int] = {}
    model = YOLO(str(weights))
    model.add_callback("on_val_end", lambda v: seen.__setitem__("n", int(v.seen)))
    kw = dict(data=str(data_yaml), split="val", imgsz=int(imgsz), batch=8, device="cpu", workers=0, plots=False,
              verbose=False, project=str(save_dir), name="val", exist_ok=True)
    kw.update(extra)
    if kw["split"] not in ("val", "train"):  # the held-out test split is never evaluated here
        raise SystemExit("refusing split other than val/train")
    t0 = time.perf_counter()
    m = model.val(**kw)
    wall = time.perf_counter() - t0
    return {
        "box_map50": float(m.box.map50), "box_map50_95": float(m.box.map),
        "box_precision": float(m.box.mp), "box_recall": float(m.box.mr),
        "mask_map50": float(m.seg.map50), "mask_map50_95": float(m.seg.map),
        "mask_precision": float(m.seg.mp), "mask_recall": float(m.seg.mr),
        "n_images": seen.get("n"), "wall_seconds": round(wall, 1),
        "torch_threads_after": __import__("torch").get_num_threads(),
        "val_kwargs": {k: v for k, v in kw.items() if k not in ("data", "project", "name", "exist_ok")},
    }


def cmd_val_selected(args) -> int:
    _cpu_env()
    data_yaml = guard_data_yaml(Path(args.data))
    sel = json.loads(Path(args.selections).read_text(encoding="utf-8"))["selections"]
    if args.only:
        sel = [s for s in sel if s["trial_id"] in args.only]
    YOLO, _ = _ultralytics(PRIVATE / "diagnostics" / "ultralytics_cache")
    out_rows = []
    t_all = time.perf_counter()
    for s in sel:
        w = Path(args.campaign) / s["weights_path"]
        sha = L.sha256_file(w)
        row = {"method": s["method"], "repeat": s["repeat"], "trial_id": s["trial_id"], "config": s["config"],
               "recorded_val_mask_map50_95": s["val_mask_map50_95"], "sha256_ok": sha == s["weights_sha256"]}
        if not row["sha256_ok"]:
            row["error"] = "sha256 mismatch: not evaluated"
            out_rows.append(row)
            continue
        extra = {"max_det": 1000} if args.protocol_match else {}
        v = run_val(YOLO, w, data_yaml, s["config"]["imgsz"], PRIVATE / "diagnostics" / "val_runs", **extra)
        row.update(v)
        row["delta_mask_map50_95_vs_recorded"] = v["mask_map50_95"] - s["val_mask_map50_95"]
        out_rows.append(row)
        print(f"{s['trial_id']}: mask {v['mask_map50_95']:.4f} (recorded {s['val_mask_map50_95']:.4f}) "
              f"{v['wall_seconds']}s", flush=True)
    total = time.perf_counter() - t_all
    name = args.name or ("val_selected_protocol_match" if args.protocol_match else "val_selected")
    write_json(Path(args.out) / f"{name}.json", {"split": "val", "device": "cpu", "torch_threads": 2,
                                                  "total_wall_seconds": round(total, 1), "rows": out_rows})
    print(f"done: {len(out_rows)} checkpoints in {total:.0f}s -> {name}.json")
    return 0


# ----------------------------------------------------------------------------------------------------------
# historical checkpoint (read-only)

SAFE_ARG_KEYS = (
    "model", "epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
    "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "box", "cls", "dfl", "hsv_h", "hsv_s", "hsv_v",
    "degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic", "mixup",
    "copy_paste", "copy_paste_mode", "auto_augment", "erasing", "crop_fraction", "close_mosaic", "overlap_mask",
    "mask_ratio", "cos_lr", "single_cls", "rect", "amp", "freeze", "dropout", "seed", "deterministic", "cache",
    "fraction", "multi_scale", "nbs", "pretrained", "max_det", "iou", "conf", "retina_masks",
)


def cmd_historical(args) -> int:
    import zipfile

    _cpu_env()
    priv = Path(args.private_dir).expanduser()
    target = priv / "best_99.pt"
    if not target.exists():
        if priv.exists() and any(priv.iterdir()):
            raise SystemExit("private dir exists and is not empty; refusing to extract into it")
        priv.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(Path(args.zip).expanduser()) as zf:
            members = [n for n in zf.namelist() if Path(n).name == "best_99.pt"]
            if len(members) != 1:
                raise SystemExit(f"expected exactly one best_99.pt in the zip, found {len(members)}")
            with zf.open(members[0]) as src, open(target, "wb") as dst:
                while block := src.read(1 << 20):
                    dst.write(block)
    sha = L.sha256_file(target)
    sha_ok = sha == HIST_SHA256
    scan = L.scan_torch_zip(target)
    result: dict[str, Any] = {"label": HIST_LABEL, "sha256": sha, "sha256_ok": sha_ok, "pickle_scan": scan}
    print(f"sha256 ok: {sha_ok}; pickle scan: {scan['verdict']} ({len(scan['globals'])} unique globals, "
          f"{len(scan['disallowed'])} disallowed, {scan['unresolved']} unresolved)")
    for g in scan["globals"]:
        print("  global:", g)
    if not sha_ok or scan["verdict"] != "PASS":
        write_json(Path(args.out) / "historical_val.json", result)
        raise SystemExit("ABORT: checksum or pickle scan failed; checkpoint not loaded")
    YOLO, torch = _ultralytics(PRIVATE / "diagnostics" / "ultralytics_cache")
    ckpt = torch.load(str(target), map_location="cpu", weights_only=False)
    targs = dict(ckpt.get("train_args") or {})
    if "model" in targs:
        targs["model"] = Path(str(targs["model"])).name
    result["embedded"] = {
        "version": ckpt.get("version"),
        "epoch": ckpt.get("epoch"),
        "best_fitness": ckpt.get("best_fitness"),
        "train_args": {k: targs[k] for k in SAFE_ARG_KEYS if k in targs},
        "train_metrics": {k: float(v) for k, v in (ckpt.get("train_metrics") or {}).items()},
        "label": "embedded metrics on the earlier study's own val split (provenance unverified)",
    }
    tr = ckpt.get("train_results")
    if isinstance(tr, dict) and tr:
        cols = {str(k).strip(): [float(x) for x in v] for k, v in tr.items()}
        if L.MASK_MAP in cols:
            m, m50 = cols[L.MASK_MAP], cols.get(L.MASK_MAP50, [])
            n = len(m)
            pick = sorted({e for e in (5, 10, 20, 30, 50, 75, 100, n) if e <= n})
            result["embedded"]["train_results_curve"] = {
                "n_epochs": n,
                "mask_map50_95_at_epoch": {str(e): m[e - 1] for e in pick},
                "mask_map50_at_epoch": {str(e): m50[e - 1] for e in pick} if m50 else None,
                "best_epoch_mask_map50_95": int(max(range(n), key=lambda i: m[i]) + 1),
                "summary": L.curve_summary(cols, int(targs.get("epochs", n))),
                "label": "earlier study's own val split - leak-prone, shape only",
            }
    del ckpt
    nparams = None
    try:
        y = YOLO(str(target))
        nparams = int(sum(p.numel() for p in y.model.parameters()))
    except Exception as e:  # noqa: BLE001
        result["load_error"] = type(e).__name__
    result["n_parameters"] = nparams
    data_yaml = guard_data_yaml(Path(args.data))
    v = run_val(YOLO, target, data_yaml, 640, PRIVATE / "diagnostics" / "val_runs")
    result["val_ours"] = {"label": HIST_LABEL, **v}
    if args.protocol_match:
        result["val_ours_maxdet1000_batch16"] = {
            "label": HIST_LABEL, **run_val(YOLO, target, data_yaml, 640, PRIVATE / "diagnostics" / "val_runs",
                                           max_det=1000, batch=16)}
    if args.train_split_check:
        # Leak indicator: a model trained on (most of) our train AND val frames scores alike on both splits,
        # whereas our own models (trained on train only) drop from train to val.
        sel = json.loads((ROOT / "results" / "main_v1" / "selections.json").read_text(encoding="utf-8"))
        ours = max((s for s in sel["selections"] if s["config"]["imgsz"] == 640),
                   key=lambda s: s["val_mask_map50_95"])
        w = CAMPAIGN / ours["weights_path"]
        if L.sha256_file(w) != ours["weights_sha256"]:
            raise SystemExit("sha256 mismatch of the comparison checkpoint")
        result["train_split_check"] = {
            "note": "same val call with split='train' (596 frames); our model was trained on these frames",
            "historical_on_train": {"label": HIST_LABEL, **run_val(YOLO, target, data_yaml, 640,
                                                                  PRIVATE / "diagnostics" / "val_runs",
                                                                  split="train")},
            "ours_trial_id": ours["trial_id"],
            "ours_on_train": run_val(YOLO, w, data_yaml, 640, PRIVATE / "diagnostics" / "val_runs", split="train"),
            "ours_on_val": run_val(YOLO, w, data_yaml, 640, PRIVATE / "diagnostics" / "val_runs"),
        }
    write_json(Path(args.out) / "historical_val.json", result)
    print(f"[{HIST_LABEL}] val: box mAP50 {v['box_map50']:.4f} mAP50-95 {v['box_map50_95']:.4f}; mask mAP50 "
          f"{v['mask_map50']:.4f} mAP50-95 {v['mask_map50_95']:.4f}; {v['wall_seconds']}s")
    return 0


# ----------------------------------------------------------------------------------------------------------
# labels


def cmd_labels(args) -> int:
    root = Path(args.dataset).expanduser()
    w, h = args.width, args.height
    # image sizes come from results/data_summary.json: images are never opened
    ds =json.loads((ROOT / "results" / "data_summary.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {"image_size_assumed": [w, h], "data_summary_image_sizes": {}}
    for split in ("train", "val"):  # never 'test'
        sizes = ds["splits"][split]["image_sizes"]
        out["data_summary_image_sizes"][split] = sizes
        if list(sizes) != [f"{w}x{h}"]:
            raise SystemExit(f"{split}: image sizes differ from {w}x{h}; pass --width/--height")
        ldir = root / "labels" / split
        labels = {p.stem: p.read_text(encoding="utf-8") for p in sorted(ldir.glob("*.txt"))}
        out[split] = L.label_split_stats(labels, w, h)
        s = out[split]
        print(f"{split}: {s['images']} images, {s['instances']} instances, {s['images_with_0_labels']} empty; "
              f"median area {s['area_px']['q50']:.0f} px2; buckets {s['size_buckets']}; flags {s['flags']}; "
              f"overlapping pairs {s['overlapping_pairs']}; groups {len(s['groups'])}")
    write_json(Path(args.out) / "labels_summary.json", out)
    return 0


# ----------------------------------------------------------------------------------------------------------
# summary


def _coef(cs: dict, target: str, name: str) -> dict | None:
    reg = (cs.get("factor_regression") or {}).get(target) or {}
    return (reg.get("coef") or {}).get(name)


def gap_decomposition(parts: dict[str, Any], val: list[dict]) -> dict[str, Any]:
    """Numbers behind hypotheses (a)-(f). Every entry is a validation number or a definition, never test."""
    cs = parts.get("curves_summary") or {}
    hist = parts.get("historical_val") or {}
    lab = parts.get("labels_summary") or {}
    best_ours = max(val, key=lambda r: r.get("mask_map50_95", -1)) if val else None
    t = ("reval_mask_map50_95", "reval_mask_map50")
    s640 = next((m for m in cs.get("matched_epoch_configs", [])
                 if (m["model"], m["imgsz"], m["lr0"], m["augmentation"]) == ("yolov8s-seg", 640, 0.001, "light")),
                None)
    hv = hist.get("val_ours") or {}
    out = {
        "our_best_val": None if not best_ours else {
            "trial_id": best_ours["trial_id"], "mask_map50_95": best_ours["mask_map50_95"],
            "mask_map50": best_ours["mask_map50"], "box_map50_95": best_ours["box_map50_95"],
            "box_map50": best_ours["box_map50"]},
        "a_training_length": {
            "s640_lr1e-3_light_by_epochs": s640["by_epochs"] if s640 else None,
            "ols_epochs20_vs10": {k: _coef(cs, k, "epochs=20") for k in t},
            "ols_epochs30_vs10": {k: _coef(cs, k, "epochs=30") for k in t},
            "by_epochs": {g: {k: a[k] for k in ("n", "frac_still_improving", "frac_overfitting",
                                                 "mean_gain_last_third_mask_map50_95",
                                                 "mean_gain_last_third_mask_map50", "mean_val_seg_loss_rise_from_min")}
                          for g, a in (cs.get("by_epochs") or {}).items()},
            "reference_vs_search": cs.get("reference_vs_search"),
        },
        "b_model_size": {"ols_s_vs_n": {k: _coef(cs, k, "model=yolov8s-seg") for k in t},
                         "historical_model": "yolov8s-seg (same as our best selections)"},
        "c_lr0": {"ols_1e-3_vs_3e-4": {k: _coef(cs, k, "lr0=0.001") for k in t},
                  "ols_3e-3_vs_3e-4": {k: _coef(cs, k, "lr0=0.003") for k in t},
                  "ref_defaults_effective": "optimizer=auto -> AdamW lr 0.002 (configs/references.yaml)",
                  "historical": "AdamW lr0 0.01, lrf 0.001, warmup_bias_lr 0.1"},
        "d_augmentation": {"ols_default_vs_light": {k: _coef(cs, k, "augmentation=default") for k in t},
                           "ols_heavy_vs_light": {k: _coef(cs, k, "augmentation=heavy") for k in t},
                           "historical": "mosaic 0 with scale 0.5, translate 0.1, hsv_v 0.4 (our 'default' minus mosaic) plus "
                                         "hsv_s 0.7, hsv_h 0.015 (0 in all our trials): outside our space"},
        "e_protocol": {
            "best_epoch_selection": cs.get("best_epoch_selection"),
            "val_overlapping_instances": {k: (lab.get("val") or {}).get(k) for k in (
                "instances", "instances_overlapping_another", "overlap_pixel_fraction_of_overlapping_instances")},
            "note": "8.3.15 validated with overlap_mask=True GT (overlapped pixels go to the smaller instance); "
                    "8.4.239 scores each full GT mask",
        },
        "f_leakage": {
            "historical_on_our_val": {k: hv.get(k) for k in ("box_map50", "box_map50_95", "mask_map50",
                                                             "mask_map50_95", "mask_precision", "mask_recall")},
            "label": HIST_LABEL,
            "train_split_check": hist.get("train_split_check"),
            "frame_arithmetic": "earlier report: 996 frames = 796 train + 200 val; our pool: 596 train + 200 val + "
                                "200 test = 996 frames from the same source",
        },
        "noise_floor": cs.get("replicate_noise"),
    }
    if best_ours and hv.get("mask_map50_95") is not None:
        out["f_leakage"]["historical_minus_our_best_val"] = {
            "mask_map50_95": hv["mask_map50_95"] - best_ours["mask_map50_95"],
            "mask_map50": hv["mask_map50"] - best_ours["mask_map50"],
        }
    return out


def cmd_summarize(args) -> int:
    out = Path(args.out)
    parts = {}
    for name in ("curves_summary", "val_selected", "val_selected_protocol_match", "historical_val",
                 "labels_summary"):
        p = out / f"{name}.json"
        if p.exists():
            parts[name] = json.loads(p.read_text(encoding="utf-8"))
    import numpy as np

    val = parts.get("val_selected", {}).get("rows", [])
    per_method = {}
    for m in METHODS:
        rs = [r for r in val if r["method"] == m and "mask_map50_95" in r]
        if rs:
            per_method[m] = {
                k: float(np.mean([r[k] for r in rs]))
                for k in ("box_map50", "box_map50_95", "mask_map50", "mask_map50_95", "mask_precision",
                          "mask_recall", "box_precision", "box_recall", "recorded_val_mask_map50_95",
                          "delta_mask_map50_95_vs_recorded")
            } | {"n": len(rs)}
    deltas = [r["delta_mask_map50_95_vs_recorded"] for r in val if "delta_mask_map50_95_vs_recorded" in r]
    gap = gap_decomposition(parts, val)
    diag = {
        "schema": "diagnostics/1",
        "scope": "validation split only; no test data read; historical numbers are leak-contaminated",
        "val_selected_per_method": per_method,
        "gap_decomposition": gap,
        "val_reproduction": {
            "n": len(deltas),
            "mean_abs_delta": float(np.mean(np.abs(deltas))) if deltas else None,
            "max_abs_delta": float(np.max(np.abs(deltas))) if deltas else None,
            "all_sha256_ok": all(r.get("sha256_ok") for r in val) if val else None,
        },
        **parts,
    }
    write_json(out / "diagnostics.json", diag)
    print(f"diagnostics.json written ({', '.join(parts)})")
    for m, a in per_method.items():
        print(f"  {m:<18} n={a['n']} box {a['box_map50']:.3f}/{a['box_map50_95']:.3f} mask {a['mask_map50']:.3f}/"
              f"{a['mask_map50_95']:.3f} (recorded mask {a['recorded_val_mask_map50_95']:.3f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("curves")
    p.add_argument("--campaign", default=str(CAMPAIGN))
    p.set_defaults(fn=cmd_curves)
    p = sub.add_parser("val-selected")
    p.add_argument("--campaign", default=str(CAMPAIGN))
    p.add_argument("--selections", default=str(ROOT / "results" / "main_v1" / "selections.json"))
    p.add_argument("--data", default=str(DATA_YAML))
    p.add_argument("--only", nargs="*", default=None, help="trial ids to evaluate (default: all 18)")
    p.add_argument("--protocol-match", action="store_true", help="also pass max_det=1000 like the campaign")
    p.add_argument("--name", default=None)
    p.set_defaults(fn=cmd_val_selected)
    p = sub.add_parser("historical")
    p.add_argument("--zip", required=True)
    p.add_argument("--private-dir", default=str(PRIVATE / "historical"))
    p.add_argument("--data", default=str(DATA_YAML))
    p.add_argument("--protocol-match", action="store_true")
    p.add_argument("--train-split-check", action="store_true",
                   help="also evaluate best_99 and our best 640-px selection on the TRAIN split (leak indicator)")
    p.set_defaults(fn=cmd_historical)
    p = sub.add_parser("labels")
    p.add_argument("--dataset", default=str(DATA_YAML.parent))
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=480)
    p.set_defaults(fn=cmd_labels)
    p = sub.add_parser("summarize")
    p.set_defaults(fn=cmd_summarize)
    args = ap.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
