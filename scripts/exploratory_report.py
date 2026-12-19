"""Tables and an anytime plot for the EXPLORATORY campaign (validation only; never the test split).

    python scripts/exploratory_report.py [--campaign-id overnight_exploratory_v1] [--out results/exploratory_v1]

Reads campaigns/<cid>/<method>/r*/ (trials.jsonl, llm_transcript.jsonl, events.jsonl) and writes, numbers and
code/LLM-written text only (no paths, no image names):
  trials.csv / trials.md   one row per trial: method, trial, model, imgsz, requested/completed epochs, lr0, aug,
                           mask P/R (at the epoch with the highest val mask mAP50-95), val mask mAP50 and
                           mAP50-95 (the trial's score), GPU s, status, the agent's prediction
  summary.json             per method: best trial and config, agent behaviour (tool calls, curve nudges,
                           duplicates, prediction error), reflection lessons; main_v1 validation for context
  anytime.png              best validation score so far vs GPU seconds spent, per method
  best_weights.json        per method: weights of the best trial (path relative to the campaign dir, sha256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from cilia_agent.core.store import read_json, read_jsonl  # noqa: E402
from cilia_agent.core.types import TrialRecord  # noqa: E402

NUDGE_PREFIX = "Before this run_trial"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pr_at_best(r: TrialRecord) -> tuple[float | None, float | None, int | None]:
    pts = [p for p in r.result.curve if p.val_mask_map50_95 is not None]
    if not pts:
        return None, None, None
    best = max(pts, key=lambda p: (p.val_mask_map50_95 or 0.0, -p.epoch))
    return best.val_mask_precision, best.val_mask_recall, best.epoch


def _action(content: str | None) -> str | None:
    try:
        data = json.loads(content or "")
    except json.JSONDecodeError:
        return None
    return data.get("action") if isinstance(data, dict) else None


def _markdown(df: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        if v is None or (isinstance(v, float) and v != v):
            return "-"
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-id", default="overnight_exploratory_v1")
    ap.add_argument("--campaigns-dir", type=Path, default=ROOT / "campaigns")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "exploratory_v1")
    args = ap.parse_args(argv)
    if args.campaign_id == "main_v1":
        ap.error("this report is for the exploratory campaign; main_v1 has its own pipeline")
    cdir = args.campaigns_dir / args.campaign_id
    run_dirs = sorted(p for p in cdir.glob("*/r*") if (p / "trials.jsonl").exists())
    if not run_dirs:
        print(f"no runs under {cdir.name}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)

    rows, summary, best_weights, anytime = [], {}, {}, {}
    for rd in run_dirs:
        method = rd.parent.name
        records = sorted(
            (TrialRecord.model_validate(x) for x in read_jsonl(rd / "trials.jsonl")),
            key=lambda r: r.trial_index,
        )
        cum, best_so_far, curve = 0.0, None, [(0.0, None)]
        for r in records:
            p, rec, best_ep = _pr_at_best(r)
            cum += r.budget.charged_gpu_seconds
            if r.scored and (best_so_far is None or r.result.val_mask_map50_95 > best_so_far):
                best_so_far = r.result.val_mask_map50_95
            curve.append((cum, best_so_far))
            rows.append(
                {
                    "method": method,
                    "trial": f"t{r.trial_index:02d}",
                    "model": r.config.model,
                    "imgsz": r.config.imgsz,
                    "epochs_requested": r.config.epochs,
                    "epochs_completed": r.result.epochs_completed,
                    "lr0": r.config.lr0,
                    "aug": r.config.augmentation_profile,
                    "mask_P": p,
                    "mask_R": rec,
                    "best_epoch": best_ep,
                    "val_mask_map50": r.result.val_mask_map50,
                    "val_mask_map50_95": r.result.val_mask_map50_95,
                    "gpu_s": round(r.budget.charged_gpu_seconds, 1),
                    "status": r.result.status.value,
                    "expected_val_map": r.plan.expected_val_map if r.plan else None,
                }
            )
        anytime[method] = curve
        scored = [r for r in records if r.scored]
        best = max(scored, key=lambda r: (r.result.val_mask_map50_95, -r.trial_index)) if scored else None
        s: dict = {
            "n_trials": len(records),
            "n_scored": len(scored),
            "gpu_seconds_charged": round(sum(r.budget.charged_gpu_seconds for r in records), 1),
            "best_trial": f"t{best.trial_index:02d}" if best else None,
            "best_config": best.config.model_dump() if best else None,
            "best_val_mask_map50_95": best.result.val_mask_map50_95 if best else None,
            "best_val_mask_map50": best.result.val_mask_map50 if best else None,
        }
        sr = rd / "search_result.json"
        if sr.exists():
            s["stop_reason"] = read_json(sr).get("stop_reason")
        if best is not None and best.result.weights_path:
            w = Path(best.result.weights_path)
            if w.exists():
                best_weights[method] = {
                    "trial": s["best_trial"],
                    "weights": w.resolve().relative_to(cdir.resolve()).as_posix(),
                    "sha256": _sha256(w),
                    "imgsz": best.config.imgsz,
                }
        tpath = rd / "llm_transcript.jsonl"
        if tpath.exists():
            entries = list(read_jsonl(tpath))
            decisions = [e for e in entries if e.get("kind") == "decision"]
            actions = pd.Series([_action(e.get("response_content")) for e in decisions]).value_counts()
            preds = [(r.plan.expected_val_map, r.result.val_mask_map50_95) for r in scored if r.plan]
            s["agent"] = {
                "decision_calls": len(decisions),
                "actions": {str(k): int(v) for k, v in actions.items()},
                "curve_nudges": sum(
                    1 for e in decisions if str(e.get("last_message", "")).startswith(NUDGE_PREFIX)
                ),
                "reflection_calls": sum(1 for e in entries if e.get("kind") == "reflection"),
                "rejected_or_failed_events": sum(1 for _ in read_jsonl(rd / "events.jsonl"))
                if (rd / "events.jsonl").exists()
                else 0,
                "mean_prediction_error": round(sum(e - a for e, a in preds) / len(preds), 4)
                if preds
                else None,
                "n_predictions_too_high": sum(1 for e, a in preds if e > a),
                "lessons": [r.reflection for r in records if r.reflection],
                "hypotheses": [r.plan.hypothesis for r in records if r.plan],
            }
        summary[method] = s

    sel = ROOT / "results" / "main_v1" / "selections.json"
    if sel.exists():
        by_method: dict[str, list[float]] = {}
        for x in read_json(sel)["selections"]:
            by_method.setdefault(x["method"], []).append(x["val_mask_map50_95"])
        summary["_context_main_v1_val_mask_map50_95"] = {
            m: {"mean": round(sum(v) / len(v), 4), "max": round(max(v), 4)} for m, v in by_method.items()
        }
    summary["_note"] = (
        "EXPLORATORY, validation only, 1 repeat, not pre-registered; the held-out test split was not used. "
        "Wider space and budget than main_v1, so these numbers are not comparable with the main_v1 table."
    )

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "trials.csv", index=False)
    (args.out / "trials.md").write_text(_markdown(df), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out / "best_weights.json").write_text(json.dumps(best_weights, indent=2) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.4))
    for method, pts in anytime.items():
        xs, ys = [], []
        for x, y in pts:
            if y is not None:
                xs.append(x / 60)
                ys.append(y)
        ax.step(xs, ys, where="post", label=method, linewidth=2)
    ctx = summary.get("_context_main_v1_val_mask_map50_95", {})
    if "tpe" in ctx:
        ax.axhline(
            ctx["tpe"]["max"], color="grey", linestyle=":", linewidth=1, label="main_v1 best TPE (val)"
        )
    ax.set_xlabel("GPU minutes spent")
    ax.set_ylabel("best val mask mAP50-95 so far")
    ax.set_title("Exploratory campaign (validation, 1 repeat)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "anytime.png", dpi=200)

    print(df.to_string(index=False))
    for m, s in summary.items():
        if not m.startswith("_"):
            print(
                f"{m}: best {s['best_trial']} val mAP50-95 {s['best_val_mask_map50_95']} mAP50 {s['best_val_mask_map50']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
