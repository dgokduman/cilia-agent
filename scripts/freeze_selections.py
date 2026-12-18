"""Freeze every run's selected model before the test set is used.

    python scripts/freeze_selections.py --campaign campaigns/main_v1 [--results-dir results] [--tag]
    python scripts/freeze_selections.py --campaign campaigns/<dev id> --allow-missing   # development only

Refuses unless the campaign is complete: every planned run (methods x repeats of configs/campaign.yaml,
references x seeds of configs/references.yaml) exists with manifest status "complete", all runs share the
campaign fingerprint (campaigns/<cid>/campaign_fingerprint.json) and, for the real campaign, used the
Ultralytics trainer. --allow-missing accepts missing runs of a DEVELOPMENT campaign only.
Writes results/<cid>/selections.json after checking each selected weights file against its recorded
sha256. With --tag it first requires a clean git tree and no existing ``selections-frozen`` tag, then
PRINTS the git commands to commit the file and create the annotated tag; it never commits or tags itself.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from cilia_agent.core.store import read_json  # noqa: E402
from cilia_agent.eval.freeze import FreezeError, freeze_for_tag, freeze_selections, load_selections  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True, help="campaigns/<campaign_id>")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--tag", action="store_true", help="require a clean tree; print commit + tag commands")
    ap.add_argument(
        "--allow-missing", action="store_true", help="development campaigns only: freeze without every run"
    )
    args = ap.parse_args(argv)
    try:
        if args.tag:
            out, commands = freeze_for_tag(args.campaign, args.results_dir, allow_missing=args.allow_missing)
        else:
            out = freeze_selections(args.campaign, args.results_dir, allow_missing=args.allow_missing)
            commands = []
    except FreezeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    _, selections = load_selections(out)
    missing = read_json(out).get("missing_runs") or []
    print(f"wrote {out.as_posix()} ({len(selections)} selections)")
    if missing:
        print(f"WARN development freeze without {len(missing)} planned run(s): {', '.join(missing)}")
    for s in selections:
        val = "-" if s.val_mask_map50_95 is None else f"{s.val_mask_map50_95:.4f}"
        print(f"  {s.method:<18} r{s.repeat}  {s.trial_id or 'no scored trial':<26} val mask mAP50-95 {val}")
    if commands:
        print("\nNothing was committed. Run these commands yourself to freeze the selections:")
        for c in commands:
            print(f"  {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
