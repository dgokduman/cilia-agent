"""Render one LLM search as a table for the paper appendix (Markdown for the README, LaTeX for the paper).

Only code-written numbers/enums and the agent's own text appear (no paths, no image-derived data). Long
hypotheses and lessons are cut to a fixed number of characters so the table fits one page.
"""

from __future__ import annotations

import pandas as pd

from ..core.types import TrialConfig, TrialStatus
from ..eval.aggregate import METHOD_LABELS, latex_escape

COLUMNS = ("Trial", "Config", "Hypothesis", "Expected", "Achieved", "Lesson")


def shorten(text: str | None, max_chars: int) -> str:
    if not text:
        return ""
    text = " ".join(str(text).split())  # one line: newlines would break both table formats
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"


def _achieved(row: pd.Series) -> str:
    if not row["scored"]:
        return str(row["status"])
    mark = " (trunc.)" if row["status"] == TrialStatus.TRUNCATED.value else ""
    return f"{row['val_mask_map50_95']:.3f}{mark}"


def trace_rows(
    trials: pd.DataFrame, method: str, repeat: int, *, hypothesis_chars: int = 110, lesson_chars: int = 140
) -> pd.DataFrame:
    """One row per trial of the chosen run, in trial order."""
    t = trials[(trials["method"] == method) & (trials["repeat"] == repeat)].sort_values("trial_index")
    rows = []
    for _, r in t.iterrows():
        cfg = TrialConfig(
            model=str(r["model"]),
            imgsz=int(r["imgsz"]),
            epochs=int(r["epochs"]),
            lr0=float(r["lr0"]),
            augmentation_profile=str(r["augmentation_profile"]),
        )
        rows.append(
            {
                "Trial": int(r["trial_index"]),
                "Config": cfg.short(),
                "Hypothesis": shorten(r["hypothesis"], hypothesis_chars),
                "Expected": "" if pd.isna(r["expected_val_map"]) else f"{r['expected_val_map']:.3f}",
                "Achieved": _achieved(r),
                "Lesson": shorten(r["reflection"], lesson_chars),
            }
        )
    return pd.DataFrame(rows, columns=list(COLUMNS))


def to_markdown(rows: pd.DataFrame, *, title: str | None = None) -> str:
    def cell(v: object) -> str:
        return str(v).replace("|", "\\|")

    lines = [f"### {title}", ""] if title else []
    lines += ["| " + " | ".join(rows.columns) + " |", "|" + "|".join("---" for _ in rows.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def to_latex(rows: pd.DataFrame, *, caption: str, label: str) -> str:
    """Double-column ``table*`` with wrapping text columns (p{...}) sized for IEEE's 7.16 in text width."""
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{r l p{6.2cm} r l p{6.2cm}}",
        r"\toprule",
        " & ".join(rows.columns) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(latex_escape(str(v)) for v in r) + r" \\" for r in rows.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def render_trace(trials: pd.DataFrame, method: str, repeat: int) -> tuple[str, str]:
    """(markdown, latex) for one run."""
    rows = trace_rows(trials, method, repeat)
    name = f"{METHOD_LABELS.get(method, method)}, repeat {repeat}"
    caption = f"Decision trace of one search ({name}): hypothesis, predicted and achieved val mask mAP50-95, lesson."
    md = to_markdown(rows, title=f"Decision trace: {name}")
    tex = to_latex(rows, caption=caption, label=f"tab:trace_{method}_r{repeat}")
    return md, tex
