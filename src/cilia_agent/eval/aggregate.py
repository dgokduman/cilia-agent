"""Turn a campaign directory into tidy pandas tables for the paper.

Design choices (pre-registered in the protocol):
- with only R=3 repeats we report descriptive statistics and per-repeat PAIRED differences (repeat r of
  every method shares the training seeds), never p-values;
- anytime curves are step functions of cumulative *charged* GPU seconds (the budget currency), sampled on
  a common grid; a search run without any trial is included as an all-NaN curve, so ``n_runs`` counts every
  run and a method's mean is defined only once EVERY run has a score;
- tables never contain weights, images or paths, so results/<cid>/ is safe to commit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..core.store import read_json, read_jsonl
from ..core.types import (
    REFERENCE_METHODS,
    SEARCH_METHODS,
    SearchResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)

METHOD_ORDER: tuple[str, ...] = (*SEARCH_METHODS, *REFERENCE_METHODS)
METHOD_LABELS: dict[str, str] = {
    "llm_reflection": "LLM + reflection",
    "llm_no_reflection": "LLM, no reflection",
    "random": "Random",
    "tpe": "TPE",
    "ref_defaults": "Ref. defaults",
    "ref_manual": "Ref. manual",
}
LLM_METHODS = ("llm_reflection", "llm_no_reflection")
BASELINES = ("random", "tpe")
RUN_METRICS = ("selected_val_map", "test_mask_map50_95", "test_mask_map50")


def method_key(method: str) -> int:
    return METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)


def sort_methods(df: pd.DataFrame, extra: Sequence[str] = ("repeat",)) -> pd.DataFrame:
    """Paper order of methods (searches, then references), then the ``extra`` columns."""
    if df.empty:
        return df.reset_index(drop=True)
    keys = ["method", *[c for c in extra if c in df.columns]]
    return df.sort_values(keys, key=lambda s: s.map(method_key) if s.name == "method" else s).reset_index(
        drop=True
    )


def _run_dirs(campaign_dir: Path) -> list[Path]:
    return sorted(p.parent for p in Path(campaign_dir).glob("*/r*/search_result.json"))


# ---------------------------------------------------------------- loading


TRIAL_COLUMNS = (
    "method",
    "repeat",
    "trial_index",
    "trial_id",
    *TrialConfig.model_fields,
    "status",
    "scored",
    "val_mask_map50_95",
    "val_mask_map50",
    "epochs_completed",
    "charged_gpu_seconds",
    "granted_gpu_seconds",
    "overrun_seconds",
    "budget_total",
    "cum_gpu_start",
    "cum_gpu_end",
    "hypothesis",
    "expected_effect",
    "expected_val_map",
    "reflection",
    "hypothesis_supported",
    "proposal_attempts",
    "llm_calls",
    "llm_invalid_actions",
    "llm_repairs",
)


def load_trials(campaign_dir: Path) -> pd.DataFrame:
    """One row per trial (TRIAL_COLUMNS, also when there is none). Records are validated against the
    TrialRecord contract while loading."""
    rows = []
    for run_dir in _run_dirs(campaign_dir):
        cum = 0.0
        records = [TrialRecord.model_validate(r) for r in read_jsonl(run_dir / "trials.jsonl")]
        for r in sorted(records, key=lambda r: r.trial_index):
            start, cum = cum, cum + r.budget.charged_gpu_seconds
            rows.append(
                {
                    "method": r.method,
                    "repeat": r.repeat,
                    "trial_index": r.trial_index,
                    "trial_id": r.trial_id,
                    **r.config.model_dump(),
                    "status": r.result.status.value,
                    "scored": r.scored,
                    "val_mask_map50_95": r.result.val_mask_map50_95,
                    "val_mask_map50": r.result.val_mask_map50,
                    "epochs_completed": r.result.epochs_completed,
                    "charged_gpu_seconds": r.budget.charged_gpu_seconds,
                    "granted_gpu_seconds": r.budget.granted_gpu_seconds,
                    "overrun_seconds": r.budget.overrun_seconds,
                    "budget_total": r.budget.total_gpu_seconds,
                    "cum_gpu_start": start,
                    "cum_gpu_end": cum,
                    "hypothesis": r.plan.hypothesis if r.plan else None,
                    "expected_effect": r.plan.expected_effect if r.plan else None,
                    "expected_val_map": r.plan.expected_val_map if r.plan else None,
                    "reflection": r.reflection,
                    "hypothesis_supported": r.hypothesis_supported,
                    "proposal_attempts": r.proposal_attempts,
                    "llm_calls": r.llm.calls,
                    "llm_invalid_actions": r.llm.invalid_actions,
                    "llm_repairs": r.llm.repairs,
                }
            )
    return sort_methods(pd.DataFrame(rows, columns=list(TRIAL_COLUMNS)), ("repeat", "trial_index"))


# searcher diagnostics that only the run's manifest summary holds (campaign.searcher_stats, batch check)
MANIFEST_STATS = ("n_reflection_failures", "tpe_n_duplicates", "tpe_n_fallbacks", "n_batch_reduced")


def _manifest_stats(run_dir: Path) -> dict[str, float]:
    path = run_dir / "manifest.json"
    summary = (read_json(path).get("summary") or {}) if path.exists() else {}
    return {k: math.nan if summary.get(k) is None else summary[k] for k in MANIFEST_STATS}


def load_runs(campaign_dir: Path) -> pd.DataFrame:
    """One row per search_result.json (searches and references), plus the manifest's searcher diagnostics
    (NaN where a method has no such counter or the manifest predates it)."""
    rows = []
    for run_dir in _run_dirs(campaign_dir):
        sr = SearchResult.model_validate(read_json(run_dir / "search_result.json"))
        ledger = run_dir / "ledger.json"
        rows.append(
            {
                "method": sr.method,
                "repeat": sr.repeat,
                "kind": "reference" if sr.method in REFERENCE_METHODS else "search",
                "selected_trial_id": sr.selected_trial_id,
                "selected_val_map": sr.selected_val_mask_map50_95,
                "n_trials": sr.n_trials,
                "n_scored": sr.n_scored,
                "n_failed": sr.n_failed,
                "n_rejected": sr.n_rejected,
                "gpu_seconds_used": sr.gpu_seconds_used,
                "overrun_seconds": sr.overrun_seconds,
                "budget_total": read_json(ledger)["total"] if ledger.exists() else math.nan,
                "llm_calls": sr.llm.calls,
                "llm_prompt_tokens": sr.llm.prompt_tokens,
                "llm_output_tokens": sr.llm.output_tokens,
                "llm_tokens": sr.llm.prompt_tokens + sr.llm.output_tokens,
                "llm_wall_seconds": sr.llm.wall_seconds,
                "llm_invalid_actions": sr.llm.invalid_actions,
                "llm_repairs": sr.llm.repairs,
                "wall_seconds": sr.wall_seconds,
                "stop_reason": sr.stop_reason,
                **_manifest_stats(run_dir),
            }
        )
    return sort_methods(pd.DataFrame(rows))


def load_events(campaign_dir: Path) -> pd.DataFrame:
    """Runner events (rejections, proposal failures, stops); one row per event."""
    rows = []
    for run_dir in _run_dirs(campaign_dir):
        method, repeat = run_dir.parent.name, int(run_dir.name[1:])
        for e in read_jsonl(run_dir / "events.jsonl"):
            errors = [str(x) for x in e.get("errors") or []]
            rows.append(
                {
                    "method": method,
                    "repeat": repeat,
                    "event": e.get("event"),
                    "n_errors": len(errors),
                    "is_duplicate": any("duplicate" in x for x in errors),
                }
            )
    return pd.DataFrame(rows, columns=["method", "repeat", "event", "n_errors", "is_duplicate"])


def _action(content: Any) -> str | None:
    """The agent's action name, read from the JSON it returned (None if it is not a JSON object)."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return None
    if isinstance(content, dict):
        value = content.get("action")
        return str(value) if value is not None else None
    return None


def load_transcripts(campaign_dir: Path) -> pd.DataFrame:
    """llm_transcript.jsonl of the LLM runs, reduced to (kind, trial_index, action, calls)."""
    rows = []
    for run_dir in _run_dirs(campaign_dir):
        for e in read_jsonl(run_dir / "llm_transcript.jsonl"):
            rows.append(
                {
                    "method": run_dir.parent.name,
                    "repeat": int(run_dir.name[1:]),
                    "kind": e.get("kind"),
                    "trial_index": e.get("trial_index"),
                    "action": _action(e.get("response_content")),
                }
            )
    return pd.DataFrame(rows, columns=["method", "repeat", "kind", "trial_index", "action"])


def load_test_results(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    return sort_methods(pd.DataFrame(list(read_jsonl(path))))


@dataclass
class CampaignData:
    campaign_id: str
    trials: pd.DataFrame
    runs: pd.DataFrame
    events: pd.DataFrame
    transcripts: pd.DataFrame
    test: pd.DataFrame | None


def load_campaign(campaign_dir: Path, results_dir: Path = Path("results")) -> CampaignData:
    campaign_dir = Path(campaign_dir)
    cid = campaign_dir.name
    return CampaignData(
        campaign_id=cid,
        trials=load_trials(campaign_dir),
        runs=load_runs(campaign_dir),
        events=load_events(campaign_dir),
        transcripts=load_transcripts(campaign_dir),
        test=load_test_results(Path(results_dir) / cid / "test_results.jsonl"),
    )


# ---------------------------------------------------------------- tables


def run_table(runs: pd.DataFrame, trials: pd.DataFrame, test: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per method x repeat: selection, test scores (if evaluated), trial counts, GPU and LLM cost."""
    table = runs.copy()
    truncated = trials[trials["status"] == TrialStatus.TRUNCATED.value].groupby(["method", "repeat"]).size()
    table["n_truncated"] = [
        int(truncated.get((m, r), 0)) for m, r in zip(table["method"], table["repeat"], strict=True)
    ]
    if test is not None and not test.empty:
        cols = ["method", "repeat", "test_mask_map50_95", "test_mask_map50"]
        table = table.merge(test[cols], on=["method", "repeat"], how="left")
    else:
        table["test_mask_map50_95"] = math.nan
        table["test_mask_map50"] = math.nan
    keep = [
        "method",
        "repeat",
        "kind",
        "selected_trial_id",
        "selected_val_map",
        "test_mask_map50_95",
        "test_mask_map50",
        "n_trials",
        "n_scored",
        "n_failed",
        "n_rejected",
        "n_truncated",
        "gpu_seconds_used",
        "overrun_seconds",
        "llm_calls",
        "llm_tokens",
        "llm_wall_seconds",
        "stop_reason",
    ]
    return sort_methods(table[keep])


SUMMARY_METRICS = (
    "selected_val_map",
    "test_mask_map50_95",
    "test_mask_map50",
    "n_trials",
    "n_scored",
    "n_failed",
    "n_rejected",
    "n_truncated",
    "gpu_seconds_used",
    "overrun_seconds",
    "llm_calls",
    "llm_tokens",
    "llm_wall_seconds",
)


def method_summary(table: pd.DataFrame, metrics: Sequence[str] = SUMMARY_METRICS) -> pd.DataFrame:
    """Long format: method, metric, n, mean, std (ddof=1), min, max over repeats. No p-values (R=3)."""
    rows = []
    for method, g in table.groupby("method", sort=False):
        for metric in metrics:
            v = pd.to_numeric(g[metric], errors="coerce").dropna()
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "n": len(v),
                    "mean": v.mean() if len(v) else math.nan,
                    "std": v.std(ddof=1) if len(v) > 1 else math.nan,
                    "min": v.min() if len(v) else math.nan,
                    "max": v.max() if len(v) else math.nan,
                }
            )
    return sort_methods(pd.DataFrame(rows), ())


def paired_differences(
    table: pd.DataFrame,
    metrics: Sequence[str] = ("selected_val_map", "test_mask_map50_95"),
    baselines: Sequence[str] = BASELINES,
) -> pd.DataFrame:
    """method - baseline for each repeat (paired because repeat r uses the same training seeds)."""
    rows = []
    search = table[table["kind"] == "search"]
    for metric in metrics:
        wide = search.pivot_table(index="repeat", columns="method", values=metric, aggfunc="first")
        for base in baselines:
            if base not in wide:
                continue
            for method in wide.columns:
                if method == base:
                    continue
                for repeat, diff in (wide[method] - wide[base]).items():
                    rows.append(
                        {
                            "metric": metric,
                            "method": method,
                            "baseline": base,
                            "repeat": int(repeat),
                            "value": wide.at[repeat, method],
                            "baseline_value": wide.at[repeat, base],
                            "diff": diff,
                        }
                    )
    cols = ["metric", "method", "baseline", "repeat", "value", "baseline_value", "diff"]
    return sort_methods(pd.DataFrame(rows, columns=cols), ("metric", "baseline", "repeat"))


def paired_summary(diffs: pd.DataFrame) -> pd.DataFrame:
    """Mean / min / max paired difference and how many repeats the method beat the baseline."""
    if diffs.empty:
        return pd.DataFrame(
            columns=["metric", "method", "baseline", "n", "mean_diff", "min_diff", "max_diff", "wins"]
        )
    d = diffs.dropna(subset=["diff"])
    out = (
        d.groupby(["metric", "method", "baseline"], sort=False)["diff"]
        .agg(n="count", mean_diff="mean", min_diff="min", max_diff="max", wins=lambda x: int((x > 0).sum()))
        .reset_index()
    )
    return sort_methods(out, ("metric", "baseline"))


# ---------------------------------------------------------------- anytime curves


def anytime_grid(trials: pd.DataFrame, step: float = 10.0, runs: pd.DataFrame | None = None) -> np.ndarray:
    """0 .. max(budget, largest cumulative charge) in ``step`` GPU seconds (budgets of ``runs`` included, so
    a campaign whose runs have no trials still gets its budget axis)."""
    search = trials[~trials["method"].isin(REFERENCE_METHODS)] if len(trials) else trials
    values = [search["budget_total"].max(), search["cum_gpu_end"].max()] if len(search) else []
    if runs is not None and len(runs) and "budget_total" in runs:
        values.append(runs.loc[~runs["method"].isin(REFERENCE_METHODS), "budget_total"].max())
    finite = [float(v) for v in values if pd.notna(v)]
    upper = max(finite) if finite else 0.0
    return np.arange(0.0, math.ceil(upper / step) * step + step / 2, step)


def best_so_far(
    cum_end: Sequence[float], scores: Sequence[float | None], grid: Iterable[float]
) -> np.ndarray:
    """Best score among trials whose charged GPU time ended at or before each grid point (NaN = none yet)."""
    grid = np.asarray(list(grid), dtype=float)
    out = np.full(grid.shape, np.nan)
    vals = np.array([np.nan if s is None or pd.isna(s) else float(s) for s in scores], dtype=float)
    if not len(vals):
        return out
    running = np.fmax.accumulate(vals)  # fmax skips NaN, i.e. failed trials never lower the best
    idx = np.searchsorted(np.asarray(cum_end, dtype=float), grid, side="right") - 1  # last trial ended <= x
    out[idx >= 0] = running[idx[idx >= 0]]
    return out


def anytime_per_run(
    trials: pd.DataFrame, grid: np.ndarray | None = None, runs: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Long table method, repeat, gpu_seconds, best_val for every search run. With ``runs`` (load_runs), a
    search run that has no trial at all (e.g. the agent stopped at once) gets an all-NaN curve instead of
    disappearing, so it still counts in ``anytime_summary``'s n_runs."""
    search = trials[~trials["method"].isin(REFERENCE_METHODS)] if len(trials) else trials
    grid = anytime_grid(trials, runs=runs) if grid is None else np.asarray(grid, dtype=float)
    parts = []
    seen: set[tuple[str, int]] = set()
    if len(search):
        for (method, repeat), g in search.groupby(["method", "repeat"], sort=False):
            g = g.sort_values("trial_index")
            best = best_so_far(g["cum_gpu_end"], g["val_mask_map50_95"], grid)
            parts.append(
                pd.DataFrame({"method": method, "repeat": repeat, "gpu_seconds": grid, "best_val": best})
            )
            seen.add((method, int(repeat)))
    if runs is not None and len(runs):
        for run in runs[~runs["method"].isin(REFERENCE_METHODS)].itertuples(index=False):
            if (run.method, int(run.repeat)) not in seen:
                parts.append(
                    pd.DataFrame(
                        {"method": run.method, "repeat": run.repeat, "gpu_seconds": grid, "best_val": np.nan}
                    )
                )
    if not parts:
        return pd.DataFrame(columns=["method", "repeat", "gpu_seconds", "best_val"])
    return sort_methods(pd.concat(parts, ignore_index=True), ("repeat", "gpu_seconds"))


def anytime_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and min-max across repeats per grid point; NaN until EVERY repeat has a score, so the mean
    never silently averages over a subset of runs."""
    rows = []
    for method, g in per_run.groupby("method", sort=False):
        n_runs = g["repeat"].nunique()
        for x, gx in g.groupby("gpu_seconds"):
            v = gx["best_val"]
            ok = v.notna().sum() == n_runs
            rows.append(
                {
                    "method": method,
                    "gpu_seconds": x,
                    "n_runs": n_runs,
                    "n_with_score": int(v.notna().sum()),
                    "mean": v.mean() if ok else math.nan,
                    "min": v.min() if ok else math.nan,
                    "max": v.max() if ok else math.nan,
                }
            )
    cols = ["method", "gpu_seconds", "n_runs", "n_with_score", "mean", "min", "max"]
    return sort_methods(pd.DataFrame(rows, columns=cols), ("gpu_seconds",))


# ---------------------------------------------------------------- export

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "±": r"$\pm$",
    "…": r"\ldots{}",
    "–": "--",
}


def latex_escape(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in text)


def _cell(value: Any, fmt: str | None) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if isinstance(value, bool | np.bool_):
        return "yes" if value else "no"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        return format(float(value), fmt or ".3f")
    return latex_escape(str(value))


def to_booktabs(
    df: pd.DataFrame,
    *,
    formats: Mapping[str, str] | None = None,
    caption: str | None = None,
    label: str | None = None,
    column_format: str | None = None,
    wide: bool = False,
) -> str:
    """Minimal booktabs writer (pandas' to_latex needs jinja2, which is not a project dependency)."""
    formats = formats or {}
    colfmt = column_format or "l" + "r" * (len(df.columns) - 1)  # label column, then numbers
    env = "table*" if wide else "table"  # table* spans both IEEE columns
    lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small"]
    if caption:
        lines.append(rf"\caption{{{latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [
        rf"\begin{{tabular}}{{{colfmt}}}",
        r"\toprule",
        " & ".join(latex_escape(str(c)) for c in df.columns) + r" \\",
    ]
    lines.append(r"\midrule")
    for row in df.itertuples(index=False):
        lines.append(
            " & ".join(_cell(v, formats.get(c)) for c, v in zip(df.columns, row, strict=True)) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"]
    return "\n".join(lines) + "\n"


def _pm(mean: float, std: float, digits: int = 3) -> str:
    if pd.isna(mean):
        return "--"
    return f"{mean:.{digits}f}" if pd.isna(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def paper_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Compact per-method table for the paper: mean ± std over repeats."""
    rows = []
    for method, g in summary.groupby("method", sort=False):
        s = g.set_index("metric")
        rows.append(
            {
                "Method": METHOD_LABELS.get(method, method),
                "Runs": int(s.at["selected_val_map", "n"]) if "selected_val_map" in s.index else 0,
                "Val mAP50-95": _pm(s.at["selected_val_map", "mean"], s.at["selected_val_map", "std"]),
                "Test mAP50-95": _pm(s.at["test_mask_map50_95", "mean"], s.at["test_mask_map50_95", "std"]),
                "Test mAP50": _pm(s.at["test_mask_map50", "mean"], s.at["test_mask_map50", "std"]),
                "Trials": _pm(s.at["n_trials", "mean"], math.nan, 1),
                "GPU s": _pm(s.at["gpu_seconds_used", "mean"], math.nan, 0),
                "LLM calls": _pm(s.at["llm_calls", "mean"], math.nan, 1),
            }
        )
    return pd.DataFrame(rows)


def build_tables(data: CampaignData) -> dict[str, pd.DataFrame]:
    table = run_table(data.runs, data.trials, data.test)
    summary = method_summary(table)
    diffs = paired_differences(table)
    per_run = anytime_per_run(data.trials, runs=data.runs)
    return {
        "runs": table,
        "summary": summary,
        "summary_paper": paper_summary(summary),
        "paired_diffs": diffs,
        "paired_summary": paired_summary(diffs),
        "anytime_runs": per_run,
        "anytime_summary": anytime_summary(per_run),
    }


# number formats by column name (default .3f): counts averaged over repeats and seconds need fewer digits
LATEX_FORMATS = {
    "gpu_seconds_used": ".0f",
    "overrun_seconds": ".0f",
    "llm_wall_seconds": ".0f",
    "mean_diff": "+.3f",
    "min_diff": "+.3f",
    "max_diff": "+.3f",
    "Decisions": ".1f",
    "Prop. fail.": ".1f",
    "Dupl.": ".1f",
    "Check rate": ".2f",
    "Trunc. frac.": ".2f",
    "Budget util.": ".2f",
}

LATEX_TABLES = {
    "runs": "Per-run results (selection by validation mask mAP50-95).",
    "summary_paper": "Per-method results over repeats (mean ± std; no significance tests with R=3).",
    "paired_summary": "Paired per-repeat differences against the Random and TPE baselines.",
}


def export_tables(
    tables: Mapping[str, pd.DataFrame], out_dir: Path, *, latex: Mapping[str, str] = LATEX_TABLES
) -> list[Path]:
    """CSV for every table; booktabs LaTeX for the tables named in ``latex`` (name -> caption)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, df in tables.items():
        csv = out_dir / f"{name}.csv"
        df.to_csv(csv, index=False)
        written.append(csv)
        if name in latex:
            tex = out_dir / f"{name}.tex"
            text = to_booktabs(
                df, formats=LATEX_FORMATS, caption=latex[name], label=f"tab:{name}", wide=len(df.columns) > 7
            )
            tex.write_text(text, encoding="utf-8")
            written.append(tex)
    return written
