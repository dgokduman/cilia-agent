"""Pilot: measure training cost per model x image size on the real data, for the agent's cost model.

    python scripts/pilot_costs.py                      # real data ($CILIA_DATA_YAML), device from campaign.yaml
    python scripts/pilot_costs.py --trainer mock       # synthetic check of the script itself

For each model x imgsz of the search space it trains one short trial (3 epochs by default, lr0 0.001, the
'default' augmentation profile) and splits its GPU seconds into
    cost = overhead + epochs * seconds_per_epoch
seconds_per_epoch = time between the ends of epoch 1 and epoch 2 (a steady epoch: epoch 1 also contains
warm-up work and the last epoch the close_mosaic dataloader restart); overhead = everything else (process
start, dataset checks, model build, final re-validation of best.pt, exit), averaged over the pilots.

Before measuring it runs one 1-epoch warm-up per model that is not measured: it downloads the weights and
builds the dataset's disk cache, so no search method pays for that inside its budget.

Writes results/pilot_costs.json (the format CostModel.from_pilot reads; numbers only, safe to commit) and
prints the suggested min_trial_seconds = estimated cost of the cheapest configuration of the search space.
The console output is also written to campaigns/_pilot/logs/pilot_costs_<UTC stamp>.log (git-ignored).
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.agent.cost_model import CostModel, cost_key  # noqa: E402
from cilia_agent.campaign import (  # noqa: E402
    PILOT_COSTS,
    CampaignError,
    GuardedTrainer,
    build_client,
    build_trainer,
    data_fingerprint,
    environment_snapshot,
    load_config,
    with_overrides,
)
from cilia_agent.cli import RunLog, add_common_args  # noqa: E402
from cilia_agent.core.space import SearchSpace  # noqa: E402
from cilia_agent.core.store import read_json, write_json  # noqa: E402
from cilia_agent.core.types import TrialConfig, TrialStatus  # noqa: E402


def steady_epoch_seconds(epoch_ends: list[float]) -> float | None:
    """Median gap between consecutive epoch ends, without the first epoch and (with 3+ epochs) the last."""
    gaps = [b - a for a, b in zip(epoch_ends, epoch_ends[1:], strict=False)]
    steady = gaps[:-1] if len(gaps) > 1 else gaps
    return statistics.median(steady) if steady else None


def effective_batch(trial_dir: Path) -> int | None:
    """Batch Ultralytics really used (it silently halves it after a first-epoch OOM); real trainer only."""
    path = trial_dir / "result.json"
    return read_json(path).get("info", {}).get("effective_batch") if path.exists() else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=3, help="epochs per pilot trial (>= 2)")
    ap.add_argument("--profile", default="default", help="augmentation profile of the pilot trials")
    ap.add_argument("--no-warmup", action="store_true", help="skip the unmeasured warm-up trials")
    ap.add_argument("--out", type=Path, help=f"default: {PILOT_COSTS.relative_to(ROOT).as_posix()}")
    ap.add_argument("--force", action="store_true", help="overwrite an existing pilot file")
    ap.add_argument("--space", type=Path, default=ROOT / "configs" / "search_space.yaml")
    add_common_args(ap, search=False, runs=False)
    args = ap.parse_args(argv)
    if args.epochs < 2:
        ap.error("--epochs must be >= 2 to separate overhead from epoch time")

    base = load_config(args.config)
    cfg = with_overrides(base, trainer=args.trainer, device=args.device)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    work = args.campaigns_dir / "_pilot" / f"{stamp}_{cfg.trainer}"
    say = RunLog(args.campaigns_dir, "_pilot", "pilot_costs")  # flushed; copy in campaigns/_pilot/logs/
    # synthetic numbers must never become the cost model of the real campaign
    out = args.out or (PILOT_COSTS if cfg.trainer == "ultralytics" else work / "pilot_costs.json")
    if out.exists() and not args.force:
        say(f"ERROR: {out.name} exists; pass --force to measure again", err=True)
        return 1
    space = SearchSpace.from_yaml(args.space)
    try:
        trainer = build_trainer(cfg, data_yaml=args.data)
    except CampaignError as e:
        say(f"ERROR: {e}", err=True)
        return 1
    if trainer.kind != "mock":  # Ollama must not hold the GPU while we measure
        trainer = GuardedTrainer(trainer, build_client(cfg), log_path=work / "gpu_guard.jsonl")
    grant = cfg.budget_gpu_seconds
    say(f"pilot with trainer {trainer.kind}, device {cfg.device}, {args.epochs} epochs, grant {grant:.0f} s")

    if not args.no_warmup:
        for model in space.dimensions["model"]:
            warm = TrialConfig(
                model=model,
                imgsz=min(space.dimensions["imgsz"]),
                epochs=1,
                lr0=0.001,
                augmentation_profile=args.profile,
            )
            r = trainer.run_trial(warm, grant, 0, trial_dir=work / f"warmup_{model}")
            say(f"  warm-up {warm.short():<28} {r.status.value:<10} {r.gpu_seconds:7.1f} s (not measured)")

    rows, spe, overheads, failed = [], {}, [], False
    for model in space.dimensions["model"]:
        for imgsz in space.dimensions["imgsz"]:
            key = cost_key(model, imgsz)
            c = TrialConfig(
                model=model, imgsz=imgsz, epochs=args.epochs, lr0=0.001, augmentation_profile=args.profile
            )
            trial_dir = work / key.replace("@", "_")
            r = trainer.run_trial(c, grant, 0, trial_dir=trial_dir)
            per_epoch = steady_epoch_seconds([p.seconds for p in r.curve])
            ok = r.status is TrialStatus.COMPLETED and per_epoch is not None
            row = {
                "key": key,
                "status": r.status.value,
                "epochs_completed": r.epochs_completed,
                "gpu_seconds": r.gpu_seconds,
                "epoch_end_seconds": [p.seconds for p in r.curve],
                "seconds_per_epoch": round(per_epoch, 3) if ok else None,
                "overhead_seconds": round(r.gpu_seconds - args.epochs * per_epoch, 3) if ok else None,
                "effective_batch": effective_batch(trial_dir),
            }
            rows.append(row)
            if ok:
                spe[key] = round(per_epoch, 3)
                overheads.append(row["overhead_seconds"])
            failed |= not ok
            say(
                f"  {key:<18} {r.status.value:<10} gpu {r.gpu_seconds:7.1f} s  "
                f"per epoch {row['seconds_per_epoch'] or '-'} s  overhead {row['overhead_seconds'] or '-'} s  "
                f"batch {row['effective_batch'] or '-'}"
            )
            if r.status is TrialStatus.FAILED_OOM:
                say("  WARN out of GPU memory: set batch: 8 in configs/fixed_train_args.yaml and rerun")
    if failed:
        say("ERROR: some pilot trials failed (see worker.log in the pilot directory); nothing written")
        return 1

    batch = trainer.inner.fixed_args.get("batch") if isinstance(trainer, GuardedTrainer) else None
    if batch and any(r["effective_batch"] and r["effective_batch"] < batch for r in rows):
        say(f"WARN Ultralytics reduced the batch below {batch} (OOM retry): set batch: 8 and rerun the pilot")
    model = CostModel(statistics.mean(overheads), spe, source="pilot")
    # cost depends only on model, imgsz and epochs (not on lr0 or augmentation)
    costs = {
        f"{cost_key(c.model, c.imgsz)} x {c.epochs} epochs": model.estimate(c, [])
        for c in space.all_configs()
    }
    cheapest, dearest = min(costs, key=costs.get), max(costs, key=costs.get)
    suggested = math.ceil(costs[cheapest])
    env = environment_snapshot()
    write_json(
        out,
        {
            "overhead_seconds": round(model.overhead_seconds, 3),
            "seconds_per_epoch": spe,
            "suggested_min_trial_seconds": suggested,
            "pilot_epochs": args.epochs,
            "augmentation_profile": args.profile,
            "trainer_kind": trainer.kind,
            "device": cfg.device,
            "dataset_id": cfg.dataset_id,  # costs depend on the data (image count and size): redo per dataset
            "data_sha256": data_fingerprint(trainer),  # content hash, never a path
            "gpu_name": env.get("gpu_name"),
            "packages": env.get("packages"),
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "measurements": rows,
        },
    )
    say(f"\nwrote {out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.name}")
    say(
        f"overhead {model.overhead_seconds:.1f} s; cheapest config {cheapest} ~{costs[cheapest]:.0f} s; most "
        f"expensive {dearest} ~{costs[dearest]:.0f} s (budget {cfg.budget_gpu_seconds:.0f} s per search)"
    )
    say(
        f"suggested: set  min_trial_seconds: {suggested}  in configs/campaign.yaml (now {cfg.min_trial_seconds:g})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
