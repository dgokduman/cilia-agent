"""Build every paper table and figure of one campaign.

    python scripts/make_figures.py --campaign campaigns/main_v1 [--out results/main_v1/figures]
                                   [--tables results/main_v1/tables] [--results-dir results]

Reads campaigns/<cid>/ (trials, search results, events, LLM transcripts) and, if present,
results/<cid>/test_results.jsonl. Writes CSV + LaTeX tables, decision traces of the LLM runs, and
figures F1-F5 (PDF + PNG). Outputs contain no weights, images of data, or paths.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on the training PC or in CI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.analysis.decision_quality import (  # noqa: E402
    decision_quality,
    decision_quality_paper,
    decision_quality_summary,
)
from cilia_agent.analysis.trace import render_trace  # noqa: E402
from cilia_agent.core.space import SearchSpace  # noqa: E402
from cilia_agent.eval.aggregate import LATEX_TABLES, LLM_METHODS, build_tables, export_tables, load_campaign  # noqa: E402
from cilia_agent.eval.plots import make_all_figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True, help="campaigns/<campaign_id>")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=None, help="figure dir (default results/<cid>/figures)")
    ap.add_argument("--tables", type=Path, default=None, help="table dir (default results/<cid>/tables)")
    ap.add_argument("--space", type=Path, default=ROOT / "configs" / "search_space.yaml")
    args = ap.parse_args(argv)

    data = load_campaign(args.campaign, args.results_dir)
    if data.runs.empty:
        print(f"ERROR: no runs found under {args.campaign.as_posix()}", file=sys.stderr)
        return 1
    base = args.results_dir / data.campaign_id
    tables_dir, fig_dir = args.tables or base / "tables", args.out or base / "figures"

    tables = build_tables(data)
    dq = decision_quality(data.runs, data.trials, data.events, data.transcripts)
    dq_summary = decision_quality_summary(dq, data.trials)
    tables |= {"decision_quality": dq, "decision_quality_summary": dq_summary}
    if not dq_summary.empty:
        tables["decision_quality_paper"] = decision_quality_paper(dq_summary)
    latex = {
        **LATEX_TABLES,
        "decision_quality_paper": "Decision quality per search method (mean over repeats).",
    }
    written = export_tables(tables, tables_dir, latex=latex)

    llm_runs = data.runs[data.runs["method"].isin(LLM_METHODS)]
    for method, repeat in zip(llm_runs["method"], llm_runs["repeat"], strict=True):
        md, tex = render_trace(data.trials, method, int(repeat))
        for suffix, text in ((".md", md), (".tex", tex)):
            path = tables_dir / f"trace_{method}_r{repeat}{suffix}"
            path.write_text(text, encoding="utf-8")
            written.append(path)

    dims = SearchSpace.from_yaml(args.space).dimensions if args.space.exists() else None
    written += make_all_figures(data, fig_dir, dimensions=dims)
    print(
        f"{data.campaign_id}: {len(data.runs)} runs, {len(data.trials)} trials, test results: "
        f"{'yes' if data.test is not None else 'not yet'}"
    )
    for p in written:
        print(f"  {p.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
