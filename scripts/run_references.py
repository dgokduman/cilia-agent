"""Train the fixed reference configurations (configs/references.yaml) once per seed; no search.

    python scripts/run_references.py                         # ref_defaults and ref_manual x seeds 0,1,2
    python scripts/run_references.py --refs ref_manual --trainer mock

Each training goes through core.runner.run_fixed with a GPU-time cap (default 3 h; not part of any search
budget) and lands in campaigns/<campaign_id>/<ref>/r<k>/, where k is the seed index - the same layout as
the searches, so freeze/aggregate/figures treat both alike. Resumable like run_campaign.py.
Use the same --trainer/--budget/--fake-llm flags as for run_campaign.py (or the same --campaign-id), so
the references land in the same campaign directory; those flags do not change the reference trainings.
The references must match the campaign's campaigns/<cid>/campaign_fingerprint.json like every search; the
console output is also written to campaigns/<cid>/logs/run_references_<UTC stamp>.log (git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.campaign import (  # noqa: E402
    CONFIG_DIR,
    DEFAULT_REFERENCE_CAP_SECONDS,
    CampaignError,
    result_line,
    run_reference,
)
from cilia_agent.cli import RunLog, add_common_args, echo, setup  # noqa: E402
from cilia_agent.core.types import REFERENCE_METHODS  # noqa: E402
from cilia_agent.searchers.fixed import load_references  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refs", nargs="+", choices=REFERENCE_METHODS, help="subset (default: all)")
    ap.add_argument("--references", type=Path, default=CONFIG_DIR / "references.yaml")
    ap.add_argument(
        "--cap-hours", type=float, default=DEFAULT_REFERENCE_CAP_SECONDS / 3600, help="GPU-time cap per run"
    )
    add_common_args(ap)
    args = ap.parse_args(argv)
    refs = load_references(args.references)
    chosen = [r for name, r in refs.items() if args.refs is None or name in args.refs]
    results = []
    say = echo
    try:
        s = setup(args)
        say = RunLog(args.campaigns_dir, s.campaign_id, "run_references")
        say(
            f"campaign {s.campaign_id}: dataset {s.cfg.dataset_id}, trainer {s.trainer.kind}, cap "
            f"{args.cap_hours:g} h per training"
        )
        for ref in chosen:
            say(f"{ref.name}: {ref.config.short()} overrides {ref.overrides} seeds {ref.seeds} - {ref.notes}")
            for k in range(len(ref.seeds)):
                say(f"  {s.campaign_id}/{ref.name}/r{k} (seed {ref.seeds[k]})")
                results.append(
                    run_reference(
                        ref,
                        k,
                        cfg=s.cfg,
                        trainer=s.trainer,
                        campaign_id=s.campaign_id,
                        space=s.space,
                        cap_seconds=args.cap_hours * 3600,
                        campaigns_dir=args.campaigns_dir,
                        restart_run=args.restart_run,
                        log=say,
                    )
                )
    except CampaignError as e:
        say(f"ERROR: {e}", err=True)
        return 1
    for r in results:
        say("  " + result_line(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
