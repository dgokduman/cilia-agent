"""One real trial on Ultralytics' public coco8-seg (4 train / 4 val images; no patient data).

Examples:
    .venv/bin/python scripts/smoke_train.py                                  # normal run (3 epochs, 320 px)
    .venv/bin/python scripts/smoke_train.py --epochs 30 --max-seconds 40     # soft-stop -> status "truncated"
    .venv/bin/python scripts/smoke_train.py --kill-test                      # hard kill -> status "timeout"
    .venv/bin/python scripts/smoke_train.py --data ~/datasets/bbbc038/yolo_v1/data.yaml --imgsz 512   # public

Use only public data here (coco8-seg, BBBC038v1): the full TrainResult is printed.

coco8-seg is downloaded into the Ultralytics datasets_dir of the trainer's private settings
(~/.cache/cilia-agent/datasets by default), pretrained weights into ~/.cache/cilia-agent/weights, and trial outputs
into ~/.cache/cilia-agent/smoke/<timestamp>: nothing lands inside the repo.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cilia_agent.core.types import TrialConfig  # noqa: E402
from cilia_agent.trainers.ultralytics_trainer import UltralyticsTrainer, default_cache_dir  # noqa: E402


def auto_device() -> str:
    """cuda "0" > mps > cpu."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="coco8-seg.yaml", help="train/val data yaml (public data only)")
    p.add_argument("--model", default="yolov8n-seg")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--profile", default="default", help="augmentation profile")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help='"auto", "0", "mps" or "cpu"')
    p.add_argument(
        "--max-seconds", type=float, default=600.0, help="GPU-second grant (small value -> truncation)"
    )
    p.add_argument("--margin", type=float, default=60.0, help="hard kill at max-seconds + margin")
    p.add_argument(
        "--kill-test", action="store_true", help="grant 1 s, margin 3 s: killed during set-up/epoch 1"
    )
    p.add_argument(
        "--out", type=Path, default=None, help="trial directory (default: cache/smoke/<timestamp>)"
    )
    a = p.parse_args()

    if a.kill_test:  # the soft stop can only act at an epoch end; set-up + epoch 1 take > 4 s -> hard kill
        a.epochs, a.max_seconds, a.margin = max(a.epochs, 50), 1.0, 3.0
    device = auto_device() if a.device == "auto" else a.device
    trial_dir = a.out or default_cache_dir() / "smoke" / time.strftime("%Y%m%d-%H%M%S")
    trainer = UltralyticsTrainer(
        a.data,
        device=device,
        fixed_args_path=ROOT / "configs" / "fixed_train_args.yaml",
        aug_profiles_path=ROOT / "configs" / "augmentation_profiles.yaml",
        hard_kill_margin_seconds=a.margin,
    )
    config = TrialConfig(
        model=a.model, imgsz=a.imgsz, epochs=a.epochs, lr0=a.lr0, augmentation_profile=a.profile
    )
    print(
        f"device={device} config={config.short()} grant={a.max_seconds}s kill_at={a.max_seconds + a.margin}s"
    )
    print(f"trial_dir={trial_dir}")
    result = trainer.run_trial(config, a.max_seconds, a.seed, trial_dir=trial_dir)
    print(result.model_dump_json(indent=2))
    run_info = trial_dir / "result.json"
    info = json.loads(run_info.read_text(encoding="utf-8")).get("info", {}) if run_info.exists() else {}
    if info:
        print("worker info:", json.dumps(info))
    ends = [0.0] + [p.seconds for p in result.curve]
    print(
        f"summary: status={result.status.value} val_mask_mAP50-95={result.val_mask_map50_95} "
        f"gpu_seconds={result.gpu_seconds} setup={info.get('setup_seconds')} "
        f"epoch_seconds={[round(b - a, 1) for a, b in zip(ends, ends[1:], strict=False)]} "
        f"val_seconds={info.get('val_seconds')} revalidation={info.get('revalidation_seconds')} "
        f"post_train={info.get('post_train_seconds')} reserve={info.get('last_reserve_seconds')} "
        f"batch={result.applied_args.get('batch')}->{result.applied_args.get('effective_batch')} "
        f"amp={result.applied_args.get('effective_amp')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
