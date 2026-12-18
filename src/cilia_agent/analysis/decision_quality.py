"""How good were the agent's decisions, beyond the final score?

Per search run we count decisions and their defects (invalid actions, repairs, proposal failures,
duplicates), how often the agent checked a config before committing to it, how well its numeric
predictions matched the outcome (MAE, Spearman), and how well it planned the budget (truncated trials,
utilisation). The budget columns are also computed for Random/TPE, which plan nothing, as a reference.

Calibration uses COMPLETED trials only: the agent predicts the score of the trial it plans, and a truncated
trial (soft-stopped at the grant, learning-rate schedule unfinished) is not that trial. Truncated trials are
reported separately (``calib_trunc_n``, ``calib_trunc_mae``). Searcher diagnostics kept in the manifests are
passed through: reflection failures (llm_reflection) and TPE's duplicate suggestions answered from history.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..core.types import REFERENCE_METHODS, TrialStatus
from ..eval.aggregate import LLM_METHODS, METHOD_LABELS, sort_methods

CHECK_ACTION = "check_config"


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho = Pearson correlation of average ranks (handles ties; no scipy needed)."""
    xs, ys = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    if len(xs) < 3 or xs.nunique() < 2 or ys.nunique() < 2:
        return math.nan
    return float(np.corrcoef(xs.rank(), ys.rank())[0, 1])


COMPLETED = (TrialStatus.COMPLETED.value,)
TRUNCATED = (TrialStatus.TRUNCATED.value,)
CALIB_COLUMNS = ("calib_n", "calib_mae", "calib_spearman", "calib_trunc_n", "calib_trunc_mae")


def calibration(trials: pd.DataFrame, statuses: Sequence[str] = COMPLETED) -> pd.DataFrame:
    """LLM trials with one of ``statuses`` (default: completed only) that carry a numeric prediction:
    method, repeat, trial_index, status, expected, achieved, abs_error."""
    cols = ["method", "repeat", "trial_index", "status", "expected_val_map", "val_mask_map50_95"]
    if trials.empty:
        return pd.DataFrame(columns=[*cols, "abs_error"])
    keep = (
        trials["method"].isin(LLM_METHODS)
        & trials["status"].isin(list(statuses))
        & trials["expected_val_map"].notna()
        & trials["val_mask_map50_95"].notna()
    )
    out = trials.loc[keep, cols].copy()
    out["abs_error"] = (out["expected_val_map"] - out["val_mask_map50_95"]).abs()
    return out.reset_index(drop=True)


def calibration_stats(cal: pd.DataFrame) -> dict[str, float]:
    if cal.empty:
        return {"calib_n": 0, "calib_mae": math.nan, "calib_spearman": math.nan}
    return {
        "calib_n": len(cal),
        "calib_mae": float(cal["abs_error"].mean()),
        "calib_spearman": spearman(cal["expected_val_map"], cal["val_mask_map50_95"]),
    }


def calibration_all(trials: pd.DataFrame) -> dict[str, float]:
    """Completed-trial calibration plus the truncated trials' count and MAE, reported separately."""
    trunc = calibration(trials, TRUNCATED)
    return {
        **calibration_stats(calibration(trials)),
        "calib_trunc_n": len(trunc),
        "calib_trunc_mae": float(trunc["abs_error"].mean()) if len(trunc) else math.nan,
    }


def _stat(run: Any, name: str) -> float:
    value = getattr(run, name, math.nan)
    return math.nan if value is None or pd.isna(value) else value


def _check_rate(tr: pd.DataFrame) -> tuple[float, int]:
    """Share of decision slots (trial_index) with at least one check_config action, and total checks."""
    if tr.empty:
        return math.nan, 0
    decisions = tr[tr["kind"] != "reflection"]
    if decisions.empty:
        return math.nan, 0
    checks = decisions[decisions["action"] == CHECK_ACTION]
    slots = decisions["trial_index"].nunique()
    return (checks["trial_index"].nunique() / slots if slots else math.nan), len(checks)


def decision_quality(
    runs: pd.DataFrame, trials: pd.DataFrame, events: pd.DataFrame, transcripts: pd.DataFrame | None = None
) -> pd.DataFrame:
    """One row per search run. A decision = one ``propose`` outcome (a trial, a rejection or a failure)."""
    rows = []
    for run in runs[~runs["method"].isin(REFERENCE_METHODS)].itertuples(index=False):
        key = (run.method, run.repeat)
        t = trials[(trials["method"] == run.method) & (trials["repeat"] == run.repeat)]
        e = events[(events["method"] == run.method) & (events["repeat"] == run.repeat)]
        decisions = run.n_trials + run.n_rejected
        is_llm = run.method in LLM_METHODS
        row = {
            "method": run.method,
            "repeat": run.repeat,
            "decisions": decisions,
            "n_trials": run.n_trials,
            "proposal_failures": int((e["event"] == "proposal_failed").sum()),
            "runner_rejections": int((e["event"] == "rejected").sum()),
            "duplicate_attempts": int(e["is_duplicate"].sum()),
            "invalid_actions_per_decision": run.llm_invalid_actions / decisions
            if is_llm and decisions
            else math.nan,
            "repairs_per_decision": run.llm_repairs / decisions if is_llm and decisions else math.nan,
            "check_config_rate": math.nan,
            "check_config_calls": 0,
            "hyp_yes": int((t["hypothesis_supported"] == "yes").sum()),
            "hyp_no": int((t["hypothesis_supported"] == "no").sum()),
            "hyp_unclear": int((t["hypothesis_supported"] == "unclear").sum()),
            "truncated_fraction": (t["status"] == TrialStatus.TRUNCATED.value).mean() if len(t) else math.nan,
            "failed_fraction": (~t["scored"]).mean() if len(t) else math.nan,
            "budget_utilisation": run.gpu_seconds_used / run.budget_total if run.budget_total else math.nan,
            "reflection_failures": _stat(run, "n_reflection_failures"),  # NaN unless llm_reflection
            "tpe_duplicate_suggestions": _stat(run, "tpe_n_duplicates"),  # NaN unless tpe
            "batch_reduced_trials": _stat(run, "n_batch_reduced"),
            **calibration_all(t),  # empty (n=0, NaN) for Random/TPE: they predict nothing
        }
        if is_llm and transcripts is not None and not transcripts.empty:
            tr = transcripts[(transcripts["method"] == key[0]) & (transcripts["repeat"] == key[1])]
            row["check_config_rate"], row["check_config_calls"] = _check_rate(tr)
        rows.append(row)
    return sort_methods(pd.DataFrame(rows))


def decision_quality_summary(dq: pd.DataFrame, trials: pd.DataFrame) -> pd.DataFrame:
    """Per method: mean over repeats of the run metrics; calibration (completed trials, and truncated ones
    separately) pooled over all repeats' trials."""
    if dq.empty:
        return dq
    numeric = dq.drop(columns=["repeat", *CALIB_COLUMNS])
    out = numeric.groupby("method", sort=False).mean(numeric_only=True).reset_index()
    pooled = [{"method": m, **calibration_all(trials[trials["method"] == m])} for m in out["method"]]
    return sort_methods(out.merge(pd.DataFrame(pooled), on="method"), ())


PAPER_COLUMNS = {
    "decisions": "Decisions",
    "invalid_actions_per_decision": "Invalid/dec.",
    "repairs_per_decision": "Repairs/dec.",
    "proposal_failures": "Prop. fail.",
    "duplicate_attempts": "Dupl.",
    "check_config_rate": "Check rate",
    "calib_mae": "Pred. MAE",
    "calib_spearman": "Spearman",
    "truncated_fraction": "Trunc. frac.",
    "budget_utilisation": "Budget util.",
}


def decision_quality_paper(summary: pd.DataFrame) -> pd.DataFrame:
    """The per-method summary with short column names for the paper table."""
    out = summary[["method", *PAPER_COLUMNS]].rename(columns=PAPER_COLUMNS)
    out.insert(0, "Method", out.pop("method").map(lambda m: METHOD_LABELS.get(m, m)))
    return out
