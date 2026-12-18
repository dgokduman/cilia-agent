"""Run the whole campaign: repeats x search methods (configs/campaign.yaml), e.g. overnight.

    python scripts/run_campaign.py                                   # the real campaign
    python scripts/run_campaign.py --trainer mock --fake-llm         # dry run of the pipeline, seconds
    python scripts/run_campaign.py --methods random tpe --budget 300 # quick subset test

Order: repeat 0 runs the methods in campaign.yaml order, every next repeat rotates that order by one
(ABCD, BCDA, CDAB), so no method always runs first. Resumable: run the same command again after a crash
or reboot; finished runs are skipped. A half-finished run stops the campaign BEFORE anything else runs,
unless --restart-run is given (the run is moved to campaigns/<cid>/_aborted/ and redone from scratch).
Before every trial the GPU guard waits until Ollama has unloaded its model, so YOLO has the whole GPU.
Every run must match campaigns/<cid>/campaign_fingerprint.json (settings, data content, code); the real
campaign starts runs only from a clean git tree. The console output is also written to
campaigns/<cid>/logs/run_campaign_<UTC stamp>.log (git-ignored); on macOS keep the machine awake with
`caffeinate -i python scripts/run_campaign.py`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.campaign import CampaignError, block_plan, result_line, run_campaign, trial_line  # noqa: E402
from cilia_agent.cli import RunLog, add_common_args, echo, setup  # noqa: E402
from cilia_agent.core.types import SEARCH_METHODS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", choices=SEARCH_METHODS, help="subset (default: all in config)")
    ap.add_argument("--repeats", type=int, help="number of repeats (default: campaign.yaml)")
    add_common_args(ap)
    args = ap.parse_args(argv)
    t0 = time.monotonic()
    say = echo
    try:
        s = setup(args)
        say = RunLog(args.campaigns_dir, s.campaign_id, "run_campaign")
        methods = [m for m in s.cfg.methods if args.methods is None or m in args.methods]
        repeats = s.cfg.repeats if args.repeats is None else args.repeats
        plan = block_plan(methods, repeats)
        say(
            f"campaign {s.campaign_id}: {len(plan)} runs ({repeats} repeats x {len(methods)} methods), "
            f"dataset {s.cfg.dataset_id}, trainer {s.trainer.kind}, device {s.cfg.device}, budget "
            f"{s.cfg.budget_gpu_seconds:.0f} GPU s per search, "
            f"LLM {'scripted stand-in' if s.client is not None else s.cfg.llm.model}"
        )
        results = run_campaign(
            s.cfg,
            space=s.space,
            trainer=s.trainer,
            campaign_id=s.campaign_id,
            methods=args.methods,
            repeats=args.repeats,
            client=s.client,
            campaigns_dir=args.campaigns_dir,
            restart_run=args.restart_run,
            on_trial=lambda r: say(trial_line(r)),
            log=say,
        )
    except CampaignError as e:
        say(f"ERROR: {e}", err=True)
        return 1
    say(f"\ndone in {(time.monotonic() - t0) / 60:.1f} min wall time:")
    for r in results:
        say("  " + result_line(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
