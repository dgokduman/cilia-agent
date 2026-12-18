"""Run ONE search (one method x one repeat) under the GPU-time budget of configs/campaign.yaml.

    python scripts/run_search.py --method llm_reflection --repeat 0
    python scripts/run_search.py --method random --trainer mock                   # synthetic, seconds
    python scripts/run_search.py --method tpe --trainer mock --fake-llm --budget 600

Writes campaigns/<campaign_id>/<method>/r<repeat>/ (trials.jsonl, events.jsonl, ledger.json,
search_result.json, manifest.json, llm_transcript.jsonl for LLM methods, trials/<trial_id>/ with the trainer
outputs). Every method uses the same loop (core.runner.run_search), trainer, budget rules and seeds.
A finished run is skipped; a half-finished one needs --restart-run (it is moved aside, never continued).
The run must match campaigns/<cid>/campaign_fingerprint.json; the console output is also written to
campaigns/<cid>/logs/run_search_<UTC stamp>.log (git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.campaign import CampaignError, result_line, run_one, trial_line  # noqa: E402
from cilia_agent.cli import RunLog, add_common_args, echo, setup  # noqa: E402
from cilia_agent.core.types import SEARCH_METHODS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=SEARCH_METHODS, help="search method")
    ap.add_argument("--repeat", type=int, default=0, help="repeat index r (sets the seeds)")
    add_common_args(ap)
    args = ap.parse_args(argv)
    say = echo
    try:
        s = setup(args)
        say = RunLog(args.campaigns_dir, s.campaign_id, "run_search")
        say(
            f"{s.campaign_id}/{args.method}/r{args.repeat}: dataset {s.cfg.dataset_id}, trainer "
            f"{s.trainer.kind}, budget {s.cfg.budget_gpu_seconds:.0f} GPU s, min trial "
            f"{s.cfg.min_trial_seconds:.0f} s, space {s.space.size} configs"
        )
        result = run_one(
            args.method,
            args.repeat,
            cfg=s.cfg,
            space=s.space,
            trainer=s.trainer,
            campaign_id=s.campaign_id,
            client=s.client,
            campaigns_dir=args.campaigns_dir,
            restart_run=args.restart_run,
            on_trial=lambda r: say(trial_line(r)),
            log=say,
        )
    except CampaignError as e:
        say(f"ERROR: {e}", err=True)
        return 1
    say(result_line(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
