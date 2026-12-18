"""Evaluate the frozen selections on the held-out test set, exactly once.

    python scripts/evaluate_test.py --campaign campaigns/main_v1 [--test-yaml PATH] [--device mps] [--force]

The test yaml comes from --test-yaml or the CILIA_TEST_YAML environment variable. Refuses unless the git
tag ``selections-frozen`` stores the current results/<cid>/selections.json and configs/fixed_train_args.yaml
is the one the campaign ran with. Every selection is evaluated with trainers.validate.validate_weights (the
same call as the re-validation of best.pt) on split "test", at the selection's imgsz, with batch and max_det
from fixed_train_args.yaml, on the training device (campaign.yaml). Each row records the hashes of the test
yaml and of the test images/labels.

The test set is used once: after an interruption, running the same command again adds only the missing rows
(if the selections, the test set and the arguments are unchanged). --force re-evaluates everything; the old
test_results.jsonl is kept as test_results.<UTC stamp>.jsonl and every new row records forced=true.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.eval.test_eval import EvaluationRefused, evaluate_selections, resolve_test_yaml  # noqa: E402


def _default_device() -> str:
    """Same device as training (configs/campaign.yaml), so test and validation use the same numerics."""
    cfg = ROOT / "configs" / "campaign.yaml"
    return (
        str(yaml.safe_load(cfg.read_text(encoding="utf-8")).get("device", "mps")) if cfg.exists() else "mps"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path, required=True, help="campaigns/<campaign_id>")
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--test-yaml", default=None, help="test data yaml (default: $CILIA_TEST_YAML)")
    ap.add_argument("--device", default=None, help='"mps", "0" (CUDA) or "cpu"; default from campaign.yaml')
    ap.add_argument(
        "--force", action="store_true", help="re-evaluate everything (old file kept, renamed; recorded)"
    )
    args = ap.parse_args(argv)
    selections = args.results_dir / args.campaign.name / "selections.json"
    try:
        rows = evaluate_selections(
            selections,
            resolve_test_yaml(args.test_yaml),
            device=args.device or _default_device(),
            force=args.force,
            campaign_dir=args.campaign,
        )
    except EvaluationRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 1
    print(f"wrote {(selections.parent / 'test_results.jsonl').as_posix()} ({len(rows)} rows)", flush=True)
    for r in rows:
        test = "-" if r["test_mask_map50_95"] is None else f"{r['test_mask_map50_95']:.4f}"
        note = " forced" if r.get("forced") else (" resumed" if r.get("resumed") else "")
        print(
            f"  {r['method']:<18} r{r['repeat']}  test mask mAP50-95 {test}  ({r['status']}{note})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
