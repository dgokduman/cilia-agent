"""Paper figures F1-F5 (IEEE two-column: 3.5 in single, 7.16 in double width; PDF + 300 dpi PNG).

Why it looks like this:
- figures are built with ``matplotlib.figure.Figure`` instead of pyplot, so no GUI backend or global
  state is involved (PNG is rendered by the Agg canvas, PDF by the PDF backend) on Windows and macOS;
- every method keeps ONE colour and ONE marker in every figure (``METHOD_STYLE``). The four search
  colours were checked with the dataviz palette validator (light mode, all pairs: worst CVD dE 8.3,
  normal-vision dE 17.2). References are context, so they get neutral greys. Marker shapes and labels
  make identity readable without colour (grayscale print, colour-vision deficiency);
- fonts are embedded as TrueType (pdf.fonttype 42), as IEEE PDF checks reject Type 3 fonts;
- every function takes data frames, never paths, so tests can call it on synthetic data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..analysis.decision_quality import TRUNCATED, calibration
from ..core.space import DIM_ORDER
from ..core.types import REFERENCE_METHODS, TrialStatus
from .aggregate import (
    LLM_METHODS,
    METHOD_LABELS,
    METHOD_ORDER,
    CampaignData,
    anytime_per_run,
    anytime_summary,
)
from .aggregate import run_table as build_run_table

COL_W, DBL_W = 3.5, 7.16  # inches
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DASH = (0, (4, 3))  # reference lines only (budget, identity, uniform share)
METHOD_STYLE: dict[str, tuple[str, str]] = {  # colour, marker
    "llm_reflection": ("#257de0", "o"),
    "llm_no_reflection": ("#ec4647", "s"),
    "random": ("#00b894", "^"),
    "tpe": ("#008a17", "D"),
    "ref_defaults": ("#666666", "X"),
    "ref_manual": ("#9c9c9c", "P"),
}
TICK_LABELS = {
    "llm_reflection": "LLM\n+refl.",
    "llm_no_reflection": "LLM\nno refl.",
    "random": "Random",
    "tpe": "TPE",
    "ref_defaults": "Ref.\ndefaults",
    "ref_manual": "Ref.\nmanual",
}
DIM_LABELS = {
    "model": "Model",
    "imgsz": "Image size",
    "epochs": "Epochs",
    "lr0": "lr0",
    "augmentation_profile": "Augmentation",
}
MAP = "mask mAP50–95"

RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method)


def _style(method: str) -> tuple[str, str]:
    return METHOD_STYLE.get(method, (INK2, "o"))


def _present(methods: Sequence[str] | pd.Series) -> list[str]:
    have = set(methods)
    return [m for m in METHOD_ORDER if m in have] + sorted(have - set(METHOD_ORDER))


def _save(fig: Figure, out: Path) -> list[Path]:
    """Write <out>.pdf and <out>.png. PDF CreationDate is dropped so reruns give identical files."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = out.parent / f"{out.name}.pdf", out.parent / f"{out.name}.png"
    fig.savefig(pdf, metadata={"CreationDate": None}, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    return [pdf, png]


def _note(ax: Any, text: str) -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=INK2)


def _method_handle(method: str, *, line: bool) -> Line2D:
    color, marker = _style(method)
    return Line2D(
        [0],
        [0],
        color=color,
        lw=1.5 if line else 0,
        marker=marker,
        ms=4,
        mec=SURFACE,
        mew=0.6,
        label=_label(method),
    )


# ---------------------------------------------------------------- F1


def plot_anytime(summary: pd.DataFrame, out: Path, *, budget: float | None = None) -> list[Path]:
    """F1: best-so-far validation score vs charged GPU seconds; mean line, min-max band over repeats."""
    with mpl.rc_context(RC):
        fig = Figure(figsize=(COL_W, 2.4), layout="constrained")
        ax = fig.subplots()
        methods = _present(summary["method"]) if len(summary) else []
        for m in methods:
            g = summary[summary["method"] == m].sort_values("gpu_seconds")
            color, marker = _style(m)
            ax.fill_between(g["gpu_seconds"], g["min"], g["max"], step="post", color=color, alpha=0.10, lw=0)
            ax.plot(g["gpu_seconds"], g["mean"], drawstyle="steps-post", color=color, lw=1.5)
            last = g.dropna(subset=["mean"]).tail(1)
            ax.plot(
                last["gpu_seconds"],
                last["mean"],
                ls="none",
                marker=marker,
                ms=4.5,
                color=color,
                mec=SURFACE,
                mew=0.8,
                clip_on=False,  # the end marker sits on the budget edge; do not cut it in half
            )
        if budget:
            ax.axvline(budget, color=INK2, lw=1.0, ls=DASH)
            ax.annotate(
                f"budget {budget:.0f} s",
                xy=(budget, 0),
                xycoords=("data", "axes fraction"),
                xytext=(-3, 3),
                textcoords="offset points",
                ha="right",
                va="bottom",
                color=INK2,
                fontsize=7,
            )
        if not methods:
            _note(ax, "no search runs")
        else:
            ax.set_xlim(0, summary["gpu_seconds"].max())
            fig.legend(
                handles=[_method_handle(m, line=True) for m in methods], loc="outside upper center", ncol=2
            )
        ax.grid(axis="y")
        ax.set_xlabel("Charged GPU time (s)")
        ax.set_ylabel(f"Best val. {MAP}")
        return _save(fig, out)


# ---------------------------------------------------------------- F2


def plot_val_vs_test(table: pd.DataFrame, out: Path) -> list[Path]:
    """F2: selected model's validation (open) and test (filled) score, one dot per repeat, bar = mean."""
    with mpl.rc_context(RC):
        fig = Figure(figsize=(COL_W, 2.5), layout="constrained")
        ax = fig.subplots()
        methods = _present(table["method"]) if len(table) else []
        has_test = "test_mask_map50_95" in table and table["test_mask_map50_95"].notna().any()
        off = 0.17 if has_test else 0.0
        for i, m in enumerate(methods):
            g = table[table["method"] == m].sort_values("repeat")
            color, marker = _style(m)
            jitter = (np.arange(len(g)) - (len(g) - 1) / 2) * 0.05  # separate repeats with equal scores
            xv, xt = i - off + jitter, i + off + jitter
            val = g["selected_val_map"].astype(float).to_numpy()
            ax.scatter(xv, val, s=20, marker=marker, facecolor=SURFACE, edgecolor=color, lw=1.0, zorder=3)
            series = [(i - off, val)]
            if has_test:
                test = g["test_mask_map50_95"].astype(float).to_numpy()
                for a, b, va, vb in zip(xv, xt, val, test, strict=True):
                    if np.isfinite(va) and np.isfinite(vb):
                        ax.plot([a, b], [va, vb], color=AXIS, lw=0.6, zorder=2)
                ax.scatter(
                    xt, test, s=28, marker=marker, facecolor=color, edgecolor=SURFACE, lw=0.4, zorder=3
                )
                series.append((i + off, test))
            for x0, v in series:
                if np.isfinite(v).any():
                    ax.plot([x0 - 0.12, x0 + 0.12], [np.nanmean(v)] * 2, color=INK, lw=1.2, zorder=4)
        refs = [i for i, m in enumerate(methods) if m in REFERENCE_METHODS]
        if refs and refs[0] > 0:
            ax.axvline(refs[0] - 0.5, color=GRID, lw=0.8)
        ax.set_xticks(range(len(methods)), [TICK_LABELS.get(m, m) for m in methods])
        ax.set_xlim(-0.6, max(len(methods), 1) - 0.4)
        ax.grid(axis="y")
        ax.set_ylabel(f"Selected model, {MAP}")
        handles = [Line2D([0], [0], ls="none", marker="o", ms=4, mfc=SURFACE, mec=INK2, label="validation")]
        if has_test:
            handles.append(
                Line2D([0], [0], ls="none", marker="o", ms=4.6, mfc=INK2, mec=SURFACE, mew=0.4, label="test")
            )
        handles.append(Line2D([0], [0], color=INK, lw=1.2, label="mean over repeats"))
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
        if not methods:
            _note(ax, "no runs")
        return _save(fig, out)


# ---------------------------------------------------------------- F3


def plot_calibration(trials: pd.DataFrame, out: Path) -> list[Path]:
    """F3: the agents' predicted vs achieved val score per trial; identity = perfect calibration.
    Completed trials are filled and make the MAE; truncated trials (schedule unfinished, so not the trial
    the agent predicted) are drawn hollow and excluded from the MAE."""
    cal = calibration(trials)
    trunc = calibration(trials, TRUNCATED)
    with mpl.rc_context(RC):
        fig = Figure(figsize=(COL_W, 3.4), layout="constrained")
        ax = fig.subplots()
        values = pd.concat(
            [
                cal["expected_val_map"],
                cal["val_mask_map50_95"],
                trunc["expected_val_map"],
                trunc["val_mask_map50_95"],
            ]
        ).astype(float)
        lo, hi = (values.min(), values.max()) if len(values) else (0.0, 1.0)
        pad = max(0.02, 0.05 * (hi - lo))
        lo, hi = max(0.0, lo - pad), min(1.0, hi + pad)
        ax.plot(
            [lo, hi], [lo, hi], color=INK2, lw=1.0, ls=DASH, zorder=1, label="perfect calibration (y = x)"
        )
        for m in LLM_METHODS:
            g, gt = cal[cal["method"] == m], trunc[trunc["method"] == m]
            color, marker = _style(m)
            if not g.empty:
                ax.scatter(
                    g["expected_val_map"],
                    g["val_mask_map50_95"],
                    s=20,
                    marker=marker,
                    color=color,
                    edgecolor=SURFACE,
                    lw=0.6,
                    zorder=3,
                    label=f"{_label(m)} (MAE {g['abs_error'].mean():.3f}, n={len(g)})",
                )
            if not gt.empty:
                ax.scatter(
                    gt["expected_val_map"],
                    gt["val_mask_map50_95"],
                    s=20,
                    marker=marker,
                    facecolor=SURFACE,
                    edgecolor=color,
                    lw=1.0,
                    zorder=3,
                    label=f"{_label(m)}, truncated (not in MAE, n={len(gt)})",
                )
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(axis="both")
        ax.set_xlabel(f"Predicted val. {MAP}")
        ax.set_ylabel(f"Achieved val. {MAP}")
        fig.legend(loc="outside upper center", ncol=1)  # outside: never hides points
        if cal.empty and trunc.empty:
            _note(ax, "no scored LLM trials with a prediction")
        return _save(fig, out)


# ---------------------------------------------------------------- F4


def plot_budget_use(trials: pd.DataFrame, out: Path, *, budget: float | None = None) -> list[Path]:
    """F4: how each search run spent its budget; one segment per trial, length = charged GPU seconds."""
    search = trials[~trials["method"].isin(REFERENCE_METHODS)]
    runs = [
        (m, r)
        for m in _present(search["method"])
        for r in sorted(search[search["method"] == m]["repeat"].unique())
    ]
    with mpl.rc_context(RC):
        fig = Figure(figsize=(DBL_W, 0.9 + 0.17 * max(len(runs), 1)), layout="constrained")
        ax = fig.subplots()
        for y, (m, r) in enumerate(runs):
            color, _ = _style(m)
            g = search[(search["method"] == m) & (search["repeat"] == r)].sort_values("trial_index")
            for t in g.itertuples(index=False):
                ax.barh(
                    y,
                    t.charged_gpu_seconds,
                    left=t.cum_gpu_start,
                    height=0.64,
                    color=color if t.scored else AXIS,
                    edgecolor=SURFACE,
                    lw=0.8,
                    hatch="////" if t.status == TrialStatus.TRUNCATED.value else None,
                )
            if y and runs[y - 1][0] != m:
                ax.axhline(y - 0.5, color=GRID, lw=0.8)
        if budget:
            ax.axvline(budget, color=INK2, lw=1.0, ls=DASH)
            ax.annotate(
                f"budget {budget:.0f} s",
                xy=(budget, -0.75),
                xytext=(-3, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                color=INK2,
                fontsize=7,
            )
        ax.set_yticks(range(len(runs)), [f"{_label(m)}  r{r}" for m, r in runs])
        ax.set_ylim(len(runs) - 0.5, -1.0)  # first method on top; strip above it holds the budget label
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.set_xlabel("Cumulative charged GPU time (s); one segment per trial")
        handles = [
            Patch(facecolor=INK2, edgecolor=SURFACE, label="completed"),
            Patch(facecolor=INK2, edgecolor=SURFACE, hatch="////", label="truncated at grant"),
            Patch(facecolor=AXIS, edgecolor=SURFACE, label="failed (charged)"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=3)
        if not runs:
            _note(ax, "no search runs")
        return _save(fig, out)


# ---------------------------------------------------------------- F5


def _share(col: pd.Series, value: Any) -> float:
    """Fraction of trials using ``value`` (floats compared with isclose: lr0 values like 3e-4)."""
    if col.empty:
        return 0.0
    hit = np.isclose(col.astype(float), value) if isinstance(value, float) else col == value
    return float(np.mean(hit))


def _value_label(dim: str, v: Any) -> str:
    if dim == "model":
        return str(v).replace("yolov8", "v8").replace("yolo11", "11").replace("-seg", "")
    return f"{v:g}" if isinstance(v, float) else str(v)


def plot_explored_configs(
    trials: pd.DataFrame, out: Path, *, dimensions: Mapping[str, Sequence[Any]] | None = None
) -> list[Path]:
    """F5: share of each method's trials (pooled over repeats) using each value of each dimension.
    The dashed line is the uniform share 1/k that an unbiased sampler would approach."""
    search = trials[~trials["method"].isin(REFERENCE_METHODS)]
    dims = (
        dict(dimensions) if dimensions else {d: sorted(search[d].unique()) for d in DIM_ORDER if d in search}
    )
    methods = _present(search["method"])
    with mpl.rc_context(RC):
        fig = Figure(figsize=(DBL_W, 2.0), layout="constrained")
        if not dims:
            _note(fig.subplots(), "no search trials")
            return _save(fig, out)
        axes = np.atleast_1d(
            fig.subplots(1, len(dims), sharey=True, width_ratios=[len(v) for v in dims.values()])
        )
        w = 0.8 / max(len(methods), 1)
        for ax, (dim, values) in zip(axes, dims.items(), strict=True):
            for j, m in enumerate(methods):
                col = search.loc[search["method"] == m, dim]
                share = [_share(col, v) for v in values]
                x = np.arange(len(values)) + (j - (len(methods) - 1) / 2) * w
                ax.bar(x, share, width=w, color=_style(m)[0], edgecolor=SURFACE, lw=0.6)
            ax.axhline(1 / len(values), color=INK2, lw=1.0, ls=DASH)
            ax.set_xticks(range(len(values)), [_value_label(dim, v) for v in values])
            ax.tick_params(axis="x", length=0)
            ax.set_title(DIM_LABELS.get(dim, dim), color=INK)
            ax.grid(axis="y")
        axes[0].set_ylabel("Share of trials")
        axes[0].set_ylim(0, 1)
        handles = [Patch(facecolor=_style(m)[0], edgecolor=SURFACE, label=_label(m)) for m in methods]
        handles.append(Line2D([0], [0], color=INK2, lw=1.0, ls=DASH, label="uniform share"))
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
        return _save(fig, out)


# ---------------------------------------------------------------- all


def make_all_figures(
    data: CampaignData, out_dir: Path, *, dimensions: Mapping[str, Sequence[Any]] | None = None
) -> list[Path]:
    out_dir = Path(out_dir)
    search = data.trials[~data.trials["method"].isin(REFERENCE_METHODS)]
    budget = float(search["budget_total"].max()) if len(search) else None
    table = build_run_table(data.runs, data.trials, data.test)
    paths: list[Path] = []
    paths += plot_anytime(
        anytime_summary(anytime_per_run(data.trials, runs=data.runs)), out_dir / "f1_anytime", budget=budget
    )
    paths += plot_val_vs_test(table, out_dir / "f2_val_vs_test")
    paths += plot_calibration(data.trials, out_dir / "f3_calibration")
    paths += plot_budget_use(data.trials, out_dir / "f4_budget_use", budget=budget)
    paths += plot_explored_configs(data.trials, out_dir / "f5_explored_configs", dimensions=dimensions)
    return paths
