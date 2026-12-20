"""Live demo for the oral exam: the LLM agent plans a trial, it is trained, and the agent reflects on it.

    python scripts/viva_demo.py                     # MockTrainer + local Ollama, 900 synthetic GPU s (~1 min)
    python scripts/viva_demo.py --fake-llm          # no Ollama needed (scripted stand-in, NOT intelligent)
    python scripts/viva_demo.py --no-reflection     # the ablation: the same agent without lessons
    python scripts/viva_demo.py --real-train --data coco8-seg.yaml --device mps   # tiny real YOLO training

For every trial it prints each LLM call as it happens (action, config, latency), the tool results, then the
hypothesis, the predicted score, the result and the lesson. Results are SYNTHETIC (MockTrainer formula)
unless --real-train. The demo uses exactly the campaign code path (campaign.run_one -> core.runner.run_search)
and writes campaigns/viva_<timestamp>/<method>/r0/ (git-ignored).
--real-train uses a tiny search space (yolov8n-seg, 320 px, 3 or 5 epochs) so a trial takes seconds; with
coco8-seg (4 public COCO images, downloaded by Ultralytics) no patient data is involved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.agent.prompts import TOOL_RESULT_PREFIX, clean_task_description  # noqa: E402
from cilia_agent.agent.scripted import scripted_client  # noqa: E402
from cilia_agent.campaign import (  # noqa: E402
    SPACE_FILE,
    build_client,
    build_trainer,
    load_config,
    run_one,
    with_overrides,
)
from cilia_agent.cli import echo  # noqa: E402
from cilia_agent.core.space import SearchSpace  # noqa: E402
from cilia_agent.core.types import TrialConfig, TrialRecord  # noqa: E402

TINY_SPACE = {  # --real-train only: every trial finishes in seconds on a laptop GPU
    "model": ("yolov8n-seg",),
    "imgsz": (320,),
    "epochs": (3, 5),
    "lr0": (0.001, 0.003),
    "augmentation_profile": ("light", "default"),
}


# --real-train on public data: the agent's task text and the dataset id must describe the data actually trained on
PUBLIC_DATASETS = {
    "bbbc038": (
        "bbbc038_v1",
        "You choose training runs (trials) for a YOLOv8 instance segmentation model (Ultralytics) on a small "
        "single-class microscopy dataset of cell nuclei (public BBBC038 images).",
    ),
    "coco8": (
        "coco8_seg",
        "You choose training runs (trials) for a YOLOv8 instance segmentation model (Ultralytics) on a tiny "
        "public sample of everyday photos (COCO8, several object classes).",
    ),
}


def dataset_settings(data: str | None, real_train: bool) -> tuple[str, str] | None:
    """(dataset_id, task text) for a public --real-train dataset, or None to keep campaign.yaml (cilia)."""
    if not real_train or not data:
        return None
    name = str(data).lower()
    for key, settings in PUBLIC_DATASETS.items():
        if key in name:
            return settings
    return None


def _short(cfg: Any) -> str:
    try:
        return TrialConfig(**cfg).short()
    except (TypeError, ValueError):
        return str(cfg)


class Narrator:
    """Wraps the LLM client and prints every call live: which action the agent chose and how long it took."""

    def __init__(self, inner: Any):
        self.inner = inner

    def __getattr__(self, name: str) -> Any:  # verify_model, loaded_models, ... go to the real client
        return getattr(self.inner, name)

    def chat(self, messages: list[dict[str, str]], *, schema: dict[str, Any], seed: int) -> Any:
        last = messages[-1]["content"]
        if last.startswith("DECISION"):
            echo(f"\n{last.splitlines()[0]}")
        elif last.startswith(TOOL_RESULT_PREFIX):
            head = last.splitlines()[0]
            name, _, payload = head[len(TOOL_RESULT_PREFIX) + 1 :].partition(": ")
            result = json.loads(payload)
            if name == "check_config":
                fits = {True: "fits", False: "does NOT fit", None: "?"}[result["fits_remaining_budget"]]
                echo(
                    f"    tool check_config: valid={result['valid']}, ~{result['estimated_gpu_seconds']} GPU s, "
                    f"{fits} the remaining {result['remaining_gpu_seconds']} s"
                )
            else:
                echo(f"    tool {name}: {len(result.get('points', []))} curve points")
        elif last.startswith("ERROR"):
            echo(f"    repair requested: {last.splitlines()[1] if len(last.splitlines()) > 1 else last}")
        t0 = time.monotonic()
        resp = self.inner.chat(messages, schema=schema, seed=seed)
        dt = time.monotonic() - t0
        try:
            data = json.loads(resp.content)
        except json.JSONDecodeError:
            data = {}
        if "lesson" in data:
            echo(
                f"    LLM {dt:5.1f} s -> reflection (hypothesis supported: {data.get('hypothesis_supported')})"
            )
        else:
            cfg = data.get("config")
            echo(f"    LLM {dt:5.1f} s -> {data.get('action')} {_short(cfg) if cfg else ''}")
            if data.get("reasoning"):
                echo(f"               reasoning: {data['reasoning']}")
        return resp


def print_trial(record: TrialRecord, synthetic: bool) -> None:
    r, plan = record.result, record.plan
    score = "-" if r.val_mask_map50_95 is None else f"{r.val_mask_map50_95:.4f}"
    echo(f"  == trial t{record.trial_index:02d}: {record.config.short()}")
    if plan:
        expected = "-" if plan.expected_val_map is None else f"{plan.expected_val_map:.3f}"
        echo(f"  hypothesis: {plan.hypothesis}")
        echo(f"  expected:   {plan.expected_effect} (predicted val mAP50-95 {expected})")
    echo(
        f"  result:     {r.status.value}, {r.epochs_completed}/{record.config.epochs} epochs, "
        f"{record.budget.charged_gpu_seconds:.0f} GPU s, val mask mAP50-95 {score}"
        f"{'  [SYNTHETIC]' if synthetic else ''}; {record.budget.remaining_after:.0f} s left"
    )
    if record.reflection:
        echo(f"  lesson:     {record.reflection} (hypothesis supported: {record.hypothesis_supported})")


def auto_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake-llm", action="store_true", help="scripted stand-in instead of Ollama")
    ap.add_argument("--no-reflection", action="store_true", help="run llm_no_reflection (the ablation)")
    ap.add_argument("--budget", type=float, help="GPU seconds (default 900 mock, 150 with --real-train)")
    ap.add_argument("--min-trial", type=float, help="default: campaign.yaml (mock) or 20 s (--real-train)")
    ap.add_argument("--real-train", action="store_true", help="real Ultralytics training on a tiny space")
    ap.add_argument("--data", default="coco8-seg.yaml", help="data yaml for --real-train")
    ap.add_argument("--device", help="for --real-train: 0, mps or cpu (default: auto)")
    ap.add_argument("--campaigns-dir", type=Path, default=ROOT / "campaigns")
    args = ap.parse_args(argv)

    method = "llm_no_reflection" if args.no_reflection else "llm_reflection"
    base = load_config()
    if args.real_train:
        space = SearchSpace(dict(TINY_SPACE))
        cfg = with_overrides(
            base,
            trainer="ultralytics",
            device=args.device or auto_device(),
            budget=args.budget or 150,
            min_trial=args.min_trial or 20,
        )
        public = dataset_settings(args.data, real_train=True)
        if public:
            dataset_id, task = public
            cfg = cfg.model_copy(
                update={
                    "dataset_id": dataset_id,
                    "llm": cfg.llm.model_copy(update={"task_description": clean_task_description(task)}),
                }
            )
        trainer = build_trainer(cfg, data_yaml=args.data)
    else:
        space = SearchSpace.from_yaml(SPACE_FILE)
        cfg = with_overrides(base, trainer="mock", budget=args.budget or 900, min_trial=args.min_trial)
        trainer = build_trainer(cfg)
    client = scripted_client(space) if args.fake_llm else build_client(cfg)
    campaign_id = f"viva_{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    synthetic = trainer.kind == "mock"

    echo(
        f"method {method}: budget {cfg.budget_gpu_seconds:.0f} GPU s, min trial {cfg.min_trial_seconds:.0f} s"
    )
    echo(f"trainer {trainer.kind}{' (SYNTHETIC scores)' if synthetic else ''}, space {space.size} configs")
    echo(f"dataset_id {cfg.dataset_id}; task text: {cfg.llm.task_description}")
    try:
        if args.fake_llm:
            echo("LLM: scripted stand-in (fixed order of untried configs; not a model)")
        else:
            info = client.verify_model()
            echo(
                f"LLM: {info['model']} digest {info['digest'][:12]}, Ollama {info['server_version']} on loopback"
            )
        t0 = time.monotonic()
        result = run_one(
            method,
            0,
            cfg=cfg,
            space=space,
            trainer=trainer,
            campaign_id=campaign_id,
            client=Narrator(client),
            campaigns_dir=args.campaigns_dir,
            on_trial=lambda rec: print_trial(rec, synthetic),
            log=lambda _msg: None,
        )
    except Exception as e:  # a demo should end with a readable message, not a traceback
        echo(f"ERROR: {type(e).__name__}: {e}", err=True)
        return 1
    llm = result.llm
    echo(
        f"\nselected {result.selected_trial_id} (val mask mAP50-95 {result.selected_val_mask_map50_95}); "
        f"{result.n_trials} trials, {result.gpu_seconds_used:.0f} GPU s, stop: {result.stop_reason}"
    )
    echo(
        f"LLM: {llm.calls} calls, {llm.wall_seconds:.0f} s generation, {llm.prompt_tokens} prompt + "
        f"{llm.output_tokens} output tokens, {llm.repairs} repairs, {llm.invalid_actions} invalid actions; "
        f"wall time {time.monotonic() - t0:.0f} s"
    )
    out = args.campaigns_dir / campaign_id / method / "r0"
    shown = out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else out.as_posix()
    echo(f"files: {shown}/ (trials.jsonl, llm_transcript.jsonl, manifest.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
