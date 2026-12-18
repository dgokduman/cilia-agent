"""Freeze, one-shot test evaluation guards, aggregation, anytime curves, decision quality, trace, figures.

Everything runs on a synthetic campaign written with the core types and core.store, with fake weights
files, manifests and campaign fingerprint, a tiny synthetic test set (random bytes), a stubbed git and a
stubbed evaluator, so no GPU, ultralytics or git repository is needed.
"""

from __future__ import annotations

import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cilia_agent.analysis.decision_quality import (
    calibration,
    decision_quality,
    decision_quality_paper,
    decision_quality_summary,
    spearman,
)
from cilia_agent.analysis.trace import render_trace, shorten
from cilia_agent.core.runner import select_best
from cilia_agent.core.store import append_jsonl, read_json, read_jsonl, write_json
from cilia_agent.core.types import (
    SCORED,
    BudgetEntry,
    LLMUsage,
    Plan,
    SearchResult,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)
from cilia_agent.data.fingerprint import canonical_sha256
from cilia_agent.eval import plots
from cilia_agent.eval.aggregate import (
    anytime_per_run,
    anytime_summary,
    best_so_far,
    build_tables,
    export_tables,
    load_campaign,
    method_summary,
    paired_differences,
    paired_summary,
    run_table,
    to_booktabs,
)
from cilia_agent.eval.freeze import (
    CAMPAIGN_FINGERPRINT_FILE,
    FROZEN_TAG,
    CampaignPlan,
    FreezeError,
    collect_selections,
    freeze_for_tag,
    freeze_selections,
    load_plan,
    resolve_weights,
)
from cilia_agent.eval.test_eval import FIXED_ARGS_FILE, EvaluationRefused, evaluate_selections

ROOT = Path(__file__).resolve().parents[1]
CID = "synth_v1"
BUDGET = 600.0
C, T, OOM, ERR = (
    TrialStatus.COMPLETED,
    TrialStatus.TRUNCATED,
    TrialStatus.FAILED_OOM,
    TrialStatus.FAILED_ERROR,
)


def cfg(model="s", imgsz=640, epochs=20, lr0=0.001, aug="default") -> TrialConfig:
    return TrialConfig(
        model=f"yolov8{model}-seg", imgsz=imgsz, epochs=epochs, lr0=lr0, augmentation_profile=aug
    )


# (config, charged GPU s, val mAP50-95 or None, status, expected_val_map or None)
RUNS: dict[tuple[str, int], list[tuple[TrialConfig, float, float | None, TrialStatus, float | None]]] = {
    ("llm_reflection", 0): [
        (cfg(), 200, 0.40, C, 0.35),
        (cfg("n", 512, 10), 150, 0.30, C, 0.32),
        (cfg(epochs=30), 250, 0.45, T, 0.50),
    ],
    ("llm_reflection", 1): [
        (cfg(imgsz=512), 300, 0.42, C, 0.40),
        (cfg("n", epochs=10), 100, None, OOM, 0.30),
        (cfg(lr0=0.003), 200, 0.44, C, 0.45),
    ],
    ("llm_no_reflection", 0): [(cfg(), 300, 0.38, C, 0.45), (cfg("n", 512, 30), 300, 0.36, C, 0.40)],
    ("llm_no_reflection", 1): [(cfg(epochs=30), 600, 0.41, T, 0.50)],
    ("random", 0): [
        (cfg("n", 512, 10, 0.0003, "heavy"), 100, 0.20, C, None),
        (cfg(epochs=30, lr0=0.003, aug="light"), 400, 0.39, C, None),
        (cfg("n"), 100, 0.33, C, None),
    ],
    ("random", 1): [(cfg(imgsz=512, epochs=10), 150, 0.35, C, None), (cfg("n", 512), 150, None, ERR, None),
                    (cfg(), 200, 0.40, C, None)],
    ("tpe", 0): [(cfg("n", 512, 10), 100, 0.25, C, None), (cfg(imgsz=512), 250, 0.41, C, None),
                 (cfg(), 250, 0.40, C, None)],
    ("tpe", 1): [(cfg(epochs=10), 200, 0.37, C, None), (cfg(aug="light"), 400, 0.42, T, None)],
    ("ref_defaults", 0): [(cfg(epochs=50, lr0=0.01), 900, 0.41, C, None)],
    ("ref_defaults", 1): [(cfg(epochs=50, lr0=0.01), 910, 0.43, C, None)],
    ("ref_manual", 0): [(cfg(epochs=50, aug="light"), 905, 0.44, C, None)],
    ("ref_manual", 1): [(cfg(epochs=50, aug="light"), 895, 0.40, C, None)],
}  # fmt: skip
LLM_USAGE = LLMUsage(
    calls=5, prompt_tokens=1000, output_tokens=200, wall_seconds=12.5, invalid_actions=1, repairs=1
)
PLAN = CampaignPlan("main_v1", tuple(RUNS))  # synth_v1 is a development campaign of this plan
# what campaign.check_campaign would record; fixed_train_args is the real file's hash (test_eval checks it)
FINGERPRINT = {
    "trainer": "mock",
    "dataset_id": "synthetic",
    "fixed_train_args": hashlib.sha256(FIXED_ARGS_FILE.read_bytes()).hexdigest(),
    "budget": BUDGET,
}
FP_SHA = canonical_sha256(FINGERPRINT)
# searcher diagnostics that only manifests hold
STATS = {
    ("llm_reflection", 0): {"n_reflection_failures": 1},
    ("llm_reflection", 1): {"n_reflection_failures": 0},
    ("tpe", 0): {"tpe_n_duplicates": 4, "tpe_n_fallbacks": 0},
    ("tpe", 1): {"tpe_n_duplicates": 2, "tpe_n_fallbacks": 0},
}


def write_fingerprint(campaign: Path, fingerprint: dict | None = None) -> None:
    fp = FINGERPRINT if fingerprint is None else fingerprint
    write_json(
        campaign / CAMPAIGN_FINGERPRINT_FILE, {"fingerprint": fp, "fingerprint_sha256": canonical_sha256(fp)}
    )


def write_manifest(run_dir: Path, method: str, repeat: int, **override) -> None:
    write_json(
        run_dir / "manifest.json",
        {
            "campaign_id": CID,
            "method": method,
            "repeat": repeat,
            "status": "complete",
            "trainer_kind": "mock",
            "campaign_fingerprint_sha256": FP_SHA,
            "summary": {"n_batch_reduced": 0, **STATS.get((method, repeat), {})},
            **override,
        },
    )


def _write_run(campaign: Path, method: str, repeat: int) -> None:
    run_dir = campaign / method / f"r{repeat}"
    is_ref, is_llm = method.startswith("ref_"), method.startswith("llm")
    records, remaining = [], BUDGET
    for k, (c, cost, val, status, expected) in enumerate(RUNS[(method, repeat)]):
        tid = f"{method}-r{repeat}-t{k:02d}"
        weights, sha = None, None
        if status in SCORED:
            w = run_dir / "trials" / tid / "weights" / "best.pt"
            w.parent.mkdir(parents=True)
            w.write_bytes(f"fake weights {tid}".encode())
            weights, sha = (
                str(w.resolve()),
                hashlib.sha256(w.read_bytes()).hexdigest(),
            )  # absolute, like a trainer
        total = cost if is_ref else BUDGET
        before, remaining = (total, 0.0) if is_ref else (remaining, max(0.0, remaining - cost))
        rec = TrialRecord(
            campaign_id=CID, method=method, repeat=repeat, trial_index=k, trial_id=tid, seed=1000 * (repeat + 1) + k,
            trainer_kind="mock", config=c,
            plan=Plan(hypothesis=f"Hypothesis {k}: a larger model helps " + "x" * 200, expected_effect="higher",
                      expected_val_map=expected) if is_llm else None,
            result=TrainResult(status=status, gpu_seconds=cost, epochs_completed=c.epochs, val_mask_map50_95=val,
                               val_mask_map50=None if val is None else val + 0.3, weights_path=weights,
                               weights_sha256=sha),
            budget=BudgetEntry(total_gpu_seconds=total, granted_gpu_seconds=before, charged_gpu_seconds=cost,
                               remaining_before=before, remaining_after=remaining, overrun_seconds=0.0),
            reflection=f"Lesson {k}" if method == "llm_reflection" else None,
            hypothesis_supported=("yes", "no", "unclear")[k % 3] if method == "llm_reflection" else None,
            started_at="2026-12-18T00:00:00+00:00", ended_at="2026-12-18T00:01:00+00:00", wall_seconds=60.0,
        )  # fmt: skip
        append_jsonl(run_dir / "trials.jsonl", rec)
        records.append(rec)
    best = select_best(records)
    n_scored = sum(r.scored for r in records)
    n_rejected = 2 if (method, repeat) == ("llm_reflection", 0) else 0
    llm = LLM_USAGE if is_llm else LLMUsage()
    write_json(
        run_dir / "search_result.json",
        SearchResult(
            campaign_id=CID, method=method, repeat=repeat, sampler_seed=1000 * (repeat + 1),
            selected_trial_id=best.trial_id, selected_config=best.config,
            selected_val_mask_map50_95=best.result.val_mask_map50_95,
            selected_weights_path=best.result.weights_path, selected_weights_sha256=best.result.weights_sha256,
            n_trials=len(records), n_scored=n_scored, n_failed=len(records) - n_scored, n_rejected=n_rejected,
            gpu_seconds_used=sum(r.budget.charged_gpu_seconds for r in records), overrun_seconds=0.0, llm=llm,
            wall_seconds=100.0, stop_reason="searcher_stop" if is_ref else "budget_exhausted",
        ),
    )  # fmt: skip
    if not is_ref:  # run_fixed writes no ledger, run_search does
        write_json(
            run_dir / "ledger.json", {"total": BUDGET, "spent": sum(c[1] for c in RUNS[(method, repeat)])}
        )
    write_manifest(run_dir, method, repeat)
    if (method, repeat) == ("llm_reflection", 0):
        events = run_dir / "events.jsonl"
        append_jsonl(
            events,
            {"event": "rejected", "errors": ["duplicate configuration s/640/20ep was already trained"]},
        )
        append_jsonl(events, {"event": "proposal_failed", "reason": "no valid JSON", "rejected": []})
        transcript = run_dir / "llm_transcript.jsonl"
        for kind, idx, content in [
            ("decision", 0, json.dumps({"action": "check_config", "config": {}})),
            ("decision", 0, json.dumps({"action": "propose"})),
            ("decision", 1, json.dumps({"action": "propose"})),
            ("decision", 2, "not json"),
            ("reflection", 0, json.dumps({"lesson": "bigger is better"})),
        ]:
            append_jsonl(
                transcript, {"kind": kind, "trial_index": idx, "response_content": content, "usage": {}}
            )


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    root = tmp_path / "campaigns" / CID
    for method, repeat in RUNS:
        _write_run(root, method, repeat)
    write_fingerprint(root)
    return root


def make_test_set(root: Path, n: int = 3) -> Path:
    """A tiny YOLO test split of random bytes (only hashed, never decoded) and its data_test.yaml."""
    rng = np.random.default_rng(0)
    for i in range(n):
        img = root / "images" / "test" / f"g{i:010d}_f{i:010d}.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(rng.bytes(64))
        label = root / "labels" / "test" / f"{img.stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n")
    yml = root / "data_test.yaml"
    yml.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {{0: cilia}}\n"
    )
    return yml


class FakeGit:
    """Stands in for ``run_git``: knows which tags exist and what selections.json looked like at the tag."""

    def __init__(self, *, tagged: str | None = None, status: str = "", toplevel: Path | None = None):
        self.tagged, self.status, self.toplevel = tagged, status, toplevel
        self.calls: list[list[str]] = []

    def __call__(self, args, cwd=None):
        args = list(args)
        self.calls.append(args)
        if args[:3] == ["rev-parse", "-q", "--verify"]:
            return "deadbeef\n" if self.tagged is not None and args[3] == f"refs/tags/{FROZEN_TAG}" else None
        if args[0] == "show":
            return self.tagged if args[1] == f"{FROZEN_TAG}:./selections.json" else None
        if args == ["rev-parse", "--show-toplevel"]:
            return f"{self.toplevel}\n" if self.toplevel else None
        if args[0] == "status":
            return self.status
        return None


class FakeVal:
    """Stands in for trainers.validate.validate_weights(split="test"); records the arguments it got."""

    KEYS = ("mask_map50_95", "mask_map50", "mask_precision", "mask_recall", "box_map50_95")

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str]] = []
        self.kwargs: list[dict] = []

    def __call__(self, weights: Path, test_yaml: Path, *, imgsz: int, device: str, batch: int, max_det: int):
        self.calls.append((weights.name, imgsz, device))
        self.kwargs.append({"batch": batch, "max_det": max_det})
        return {**{k: 0.1 * (i + 1) for i, k in enumerate(self.KEYS)}, "n_images": 3}


@pytest.fixture
def frozen(campaign: Path, tmp_path: Path) -> tuple[Path, Path, FakeGit]:
    """selections.json written, a test yaml with a 'test' split, and a git stub whose tag stores the file."""
    sel = freeze_selections(campaign, tmp_path / "results", plan=PLAN)
    return sel, make_test_set(tmp_path / "testdata"), FakeGit(tagged=sel.read_text())


# ---------------------------------------------------------------- freeze


def test_freeze_writes_relative_paths_and_hashes(campaign: Path, tmp_path: Path) -> None:
    out = freeze_selections(campaign, tmp_path / "results", plan=PLAN)
    assert out == tmp_path / "results" / CID / "selections.json"
    payload = read_json(out)
    assert payload["campaign_id"] == CID and len(payload["selections"]) == len(RUNS)
    assert payload["campaign_fingerprint_sha256"] == FP_SHA and payload["missing_runs"] == []
    by_run = {(s["method"], s["repeat"]): s for s in payload["selections"]}
    s = by_run[("llm_reflection", 0)]
    assert (
        s["trial_id"] == "llm_reflection-r0-t02" and s["val_mask_map50_95"] == 0.45 and s["kind"] == "search"
    )
    assert s["weights_path"] == "llm_reflection/r0/trials/llm_reflection-r0-t02/weights/best.pt"
    assert s["weights_sha256"] == hashlib.sha256((campaign / s["weights_path"]).read_bytes()).hexdigest()
    assert (
        by_run[("ref_manual", 1)]["kind"] == "reference"
        and by_run[("ref_manual", 1)]["config"]["epochs"] == 50
    )
    assert str(tmp_path) not in out.read_text()  # no absolute paths in a committable file
    again = freeze_selections(campaign, tmp_path / "results", plan=PLAN)
    assert again.read_text() == out.read_text()  # deterministic


def test_freeze_detects_sha_mismatch_and_missing_weights(campaign: Path) -> None:
    (campaign / "tpe" / "r0" / "trials" / "tpe-r0-t01" / "weights" / "best.pt").write_bytes(b"tampered")
    (campaign / "random" / "r1" / "trials" / "random-r1-t02" / "weights" / "best.pt").unlink()
    with pytest.raises(FreezeError) as e:
        collect_selections(campaign, plan=PLAN)
    message = str(e.value)  # every problem is listed, not only the first
    assert "tpe/r0: sha256 mismatch for tpe-r0-t01" in message
    assert "random/r1: weights file of random-r1-t02 not found" in message


def test_freeze_requires_a_complete_campaign_with_one_fingerprint(campaign: Path, tmp_path: Path) -> None:
    plan = load_plan()  # configs/: 4 methods x 3 repeats + 2 references x 3 seeds; synth_v1 has 2 repeats
    assert len(plan.runs) == 18 and plan.main_campaign_id != CID
    with pytest.raises(FreezeError, match="6 planned run\\(s\\) missing") as e:
        collect_selections(campaign, plan=plan)
    assert "llm_reflection/r2" in str(e.value) and "ref_manual/r2" in str(e.value)
    out = freeze_selections(campaign, tmp_path / "results", plan=plan, allow_missing=True)  # dev campaign: ok
    assert len(read_json(out)["missing_runs"]) == 6

    main = CampaignPlan(CID, PLAN.runs)  # the same directory treated as the REAL campaign
    with pytest.raises(FreezeError, match="only for development campaigns"):
        collect_selections(campaign, plan=main, allow_missing=True)
    with pytest.raises(FreezeError, match="needs 'ultralytics'"):  # mock runs never count for the real one
        collect_selections(campaign, plan=main)
    with pytest.raises(FreezeError, match="not planned"):
        collect_selections(campaign, plan=CampaignPlan(CID, tuple(k for k in PLAN.runs if k != ("tpe", 1))))

    write_manifest(campaign / "tpe" / "r0", "tpe", 0, status="llm_server_failure")
    write_manifest(campaign / "random" / "r1", "random", 1, campaign_fingerprint_sha256="0" * 64)
    with pytest.raises(FreezeError) as e:
        collect_selections(campaign, plan=PLAN)
    assert "tpe/r0: manifest status 'llm_server_failure'" in str(e.value)
    assert "random/r1: made under another campaign fingerprint" in str(e.value)
    (campaign / "random" / "r1" / "manifest.json").unlink()
    with pytest.raises(FreezeError, match="random/r1: no manifest.json"):
        collect_selections(campaign, plan=PLAN)

    fp = campaign / CAMPAIGN_FINGERPRINT_FILE
    write_json(fp, {**read_json(fp), "fingerprint": {**FINGERPRINT, "budget": 1.0}})  # edited by hand
    with pytest.raises(FreezeError, match="was edited"):
        collect_selections(campaign, plan=PLAN)
    fp.unlink()
    with pytest.raises(FreezeError, match="no campaign_fingerprint.json"):
        collect_selections(campaign, plan=PLAN)


def test_resolve_weights_after_moving_campaign_between_machines(campaign: Path) -> None:
    run_dir = campaign / "random" / "r0"
    windows_path = (
        r"C:\Users\lab\cilia-agent\campaigns\synth_v1\random\r0\trials\random-r0-t01\weights\best.pt"
    )
    found = resolve_weights(windows_path, run_dir, "random-r0-t01")
    assert found == run_dir / "trials" / "random-r0-t01" / "weights" / "best.pt"
    assert resolve_weights("/nowhere/else.pt", run_dir, "random-r0-t01") is None


def test_freeze_for_tag_guards(campaign: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    results = Path("results")
    with pytest.raises(FreezeError, match="already exists"):
        freeze_for_tag(campaign, results, git_fn=FakeGit(tagged="{}", toplevel=tmp_path), plan=PLAN)
    with pytest.raises(FreezeError, match="not clean"):
        freeze_for_tag(
            campaign, results, git_fn=FakeGit(status=" M src/x.py\n", toplevel=tmp_path), plan=PLAN
        )
    with pytest.raises(FreezeError, match="not inside a git repository"):
        freeze_for_tag(campaign, results, git_fn=FakeGit(toplevel=None), plan=PLAN)
    git = FakeGit(
        status=f"?? results/{CID}/selections.json\n", toplevel=tmp_path
    )  # the output itself is allowed
    out, commands = freeze_for_tag(campaign, results, git_fn=git, plan=PLAN)
    assert out.exists() and commands[0] == f"git add results/{CID}/selections.json"
    assert commands[2].startswith(f"git tag -a {FROZEN_TAG} -m")
    assert all(c[0] in ("rev-parse", "status") for c in git.calls)  # read-only git only


# ---------------------------------------------------------------- one-shot test evaluation


def test_test_eval_refuses_without_tag(frozen) -> None:
    sel, test_yaml, _ = frozen
    val = FakeVal()
    with pytest.raises(EvaluationRefused, match="not found"):
        evaluate_selections(sel, test_yaml, device="cpu", val_fn=val, campaign_dir=sel.parents[2] / "campaigns" / CID,
                            git_fn=FakeGit(tagged=None))  # fmt: skip
    assert val.calls == [] and not (sel.parent / "test_results.jsonl").exists()


def test_test_eval_refuses_changed_selections(frozen) -> None:
    sel, test_yaml, _ = frozen
    payload = read_json(sel)
    payload["selections"][0]["trial_id"] = "llm_reflection-r0-t00"  # e.g. re-selected after peeking
    val = FakeVal()
    with pytest.raises(EvaluationRefused, match="differs"):
        evaluate_selections(
            sel, test_yaml, device="cpu", val_fn=val, git_fn=FakeGit(tagged=json.dumps(payload))
        )
    assert val.calls == []


def test_test_eval_runs_once_then_refuses_unless_forced(frozen) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    git.tagged = git.tagged.replace("\n", "\r\n")  # a Windows CRLF checkout of the same content still matches
    val = FakeVal()
    rows = evaluate_selections(
        sel, test_yaml, device="cpu", val_fn=val, campaign_dir=campaign_dir, git_fn=git
    )
    out = sel.parent / "test_results.jsonl"
    assert (
        len(rows) == len(list(read_jsonl(out))) == len(RUNS) == len(val.calls)
    )  # exactly once per selection
    by_run = {(r["method"], r["repeat"]): r for r in rows}
    r = by_run[("llm_reflection", 1)]
    assert r["status"] == "evaluated" and r["forced"] is False and r["resumed"] is False
    assert r["test_mask_map50_95"] == pytest.approx(0.1) and r["test_mask_map50"] == pytest.approx(0.2)
    assert ("best.pt", 640, "cpu") in val.calls and ("best.pt", 512, "cpu") in val.calls  # selection's imgsz
    # batch / max_det come from configs/fixed_train_args.yaml (the same values as the re-validation)
    fixed = yaml.safe_load(FIXED_ARGS_FILE.read_text())
    assert val.kwargs[0] == {"batch": fixed["batch"], "max_det": fixed["max_det"]}
    assert (r["batch"], r["max_det"], r["imgsz"], r["n_images"]) == (fixed["batch"], fixed["max_det"], 640, 3)
    # every row carries the hashes of the test yaml and of the sorted test images + labels
    assert len({row["test_set_sha256"] for row in rows}) == 1 and rows[0]["test_n_images"] == 3
    assert all(len(row["test_yaml_sha256"]) == len(row["test_files_sha256"]) == 64 for row in rows)
    assert str(test_yaml.parent) not in out.read_text()  # hashes only, no path

    with pytest.raises(EvaluationRefused, match="already holds every selection"):
        evaluate_selections(sel, test_yaml, device="cpu", val_fn=val, campaign_dir=campaign_dir, git_fn=git)
    assert len(val.calls) == len(RUNS)
    first = out.read_text()
    forced = evaluate_selections(sel, test_yaml, device="cpu", val_fn=val, campaign_dir=campaign_dir, git_fn=git,
                                 force=True)  # fmt: skip
    assert all(r["forced"] for r in forced) and len(list(read_jsonl(out))) == len(RUNS)
    kept = sorted(out.parent.glob("test_results.*.jsonl"))  # the earlier file is renamed, never deleted
    assert len(kept) == 1 and kept[0].read_text() == first


def test_test_eval_resumes_missing_rows_only(frozen) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    kw = dict(device="cpu", campaign_dir=campaign_dir, git_fn=git)
    evaluate_selections(sel, test_yaml, val_fn=FakeVal(), **kw)
    out = sel.parent / "test_results.jsonl"
    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:5]))  # an interrupted evaluation: 5 of the rows were written
    val = FakeVal()
    rows = evaluate_selections(sel, test_yaml, val_fn=val, **kw)
    assert len(rows) == len(RUNS) and len(val.calls) == len(RUNS) - 5  # only the missing ones
    on_disk = list(read_jsonl(out))
    assert len(on_disk) == len(RUNS) and [r["resumed"] for r in on_disk] == [False] * 5 + [True] * (
        len(RUNS) - 5
    )
    assert not list(out.parent.glob("test_results.*.jsonl"))  # nothing renamed without --force

    out.write_text("".join(lines[:5]))
    with pytest.raises(EvaluationRefused, match="with another device"):  # other arguments: no resume
        evaluate_selections(sel, test_yaml, val_fn=FakeVal(), **{**kw, "device": "mps"})
    (test_yaml.parent / "labels" / "test" / "g0000000001_f0000000001.txt").write_text(
        "0 0.2 0.2 0.6 0.2 0.6 0.6\n"
    )
    with pytest.raises(EvaluationRefused, match="with another test_set_sha256"):  # the test set changed
        evaluate_selections(sel, test_yaml, val_fn=FakeVal(), **kw)
    out.write_text("".join(lines[:5]) + lines[5][:20])  # a crash in the middle of a row
    with pytest.raises(EvaluationRefused, match="damaged"):
        evaluate_selections(sel, test_yaml, val_fn=FakeVal(), **kw)


def test_test_eval_refuses_other_fixed_args(frozen, tmp_path: Path) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    other = tmp_path / "fixed_train_args.yaml"
    other.write_text(FIXED_ARGS_FILE.read_text().replace("max_det:", "max_det: 300  # was:"))
    val = FakeVal()
    with pytest.raises(EvaluationRefused, match="fixed_train_args.yaml differs"):
        evaluate_selections(sel, test_yaml, device="cpu", val_fn=val, campaign_dir=campaign_dir, git_fn=git,
                            fixed_args_path=other)  # fmt: skip
    write_fingerprint(campaign_dir, {**FINGERPRINT, "budget": 1.0})  # fingerprint replaced after the freeze
    with pytest.raises(EvaluationRefused, match="differs from the one the selections were frozen with"):
        evaluate_selections(sel, test_yaml, device="cpu", val_fn=val, campaign_dir=campaign_dir, git_fn=git)
    assert val.calls == [] and not (sel.parent / "test_results.jsonl").exists()


def test_test_eval_rechecks_weights_and_test_split(frozen) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    (campaign_dir / "tpe" / "r1" / "trials" / "tpe-r1-t01" / "weights" / "best.pt").write_bytes(b"swapped")
    with pytest.raises(EvaluationRefused, match="sha256"):
        evaluate_selections(
            sel, test_yaml, device="cpu", val_fn=FakeVal(), campaign_dir=campaign_dir, git_fn=git
        )
    assert not (sel.parent / "test_results.jsonl").exists()  # nothing evaluated before every hash is checked
    no_test = test_yaml.with_name("trainval.yaml")
    no_test.write_text("path: /x\ntrain: a\nval: b\n")
    with pytest.raises(EvaluationRefused, match="no 'test' split"):
        evaluate_selections(
            sel, no_test, device="cpu", val_fn=FakeVal(), campaign_dir=campaign_dir, git_fn=git
        )


# ---------------------------------------------------------------- aggregation


def test_run_table_summary_and_paired_differences(campaign: Path, tmp_path: Path) -> None:
    data = load_campaign(campaign, tmp_path / "results")
    table = run_table(data.runs, data.trials, data.test).set_index(["method", "repeat"])
    assert list(table.index.get_level_values(0).unique()) == [
        "llm_reflection", "llm_no_reflection", "random", "tpe", "ref_defaults", "ref_manual"]  # fmt: skip
    r = table.loc[("llm_reflection", 0)]
    assert (r.selected_val_map, r.n_trials, r.n_scored, r.n_truncated, r.n_rejected) == (0.45, 3, 3, 1, 2)
    assert (
        r.gpu_seconds_used == 600
        and r.llm_calls == 5
        and r.llm_tokens == 1200
        and math.isnan(r.test_mask_map50_95)
    )
    assert table.loc[("random", 1)].n_failed == 1 and table.loc[("random", 1)].gpu_seconds_used == 500

    summary = method_summary(table.reset_index()).set_index(["method", "metric"])
    s = summary.loc[("llm_reflection", "selected_val_map")]
    assert (s["n"], s["mean"], s["min"], s["max"]) == (2, pytest.approx(0.445), 0.44, 0.45)
    assert s["std"] == pytest.approx(np.std([0.45, 0.44], ddof=1))
    assert summary.loc[("ref_defaults", "selected_val_map"), "mean"] == pytest.approx(0.42)
    assert summary.loc[("tpe", "test_mask_map50_95"), "n"] == 0  # no test results yet

    diffs = paired_differences(table.reset_index())
    d = diffs[(diffs.metric == "selected_val_map") & (diffs.method == "llm_reflection")].set_index(
        ["baseline", "repeat"]
    )
    assert d.loc[("random", 0), "diff"] == pytest.approx(0.06) and d.loc[
        ("random", 1), "diff"
    ] == pytest.approx(0.04)
    assert d.loc[("tpe", 0), "diff"] == pytest.approx(0.04) and d.loc[("tpe", 1), "diff"] == pytest.approx(
        0.02
    )
    assert not diffs["method"].isin(["ref_defaults", "ref_manual"]).any()
    ps = paired_summary(diffs).set_index(["metric", "method", "baseline"])
    row = ps.loc[("selected_val_map", "llm_no_reflection", "tpe")]  # 0.38-0.41, 0.41-0.42
    assert row["mean_diff"] == pytest.approx(-0.02) and row["wins"] == 0 and row["n"] == 2
    assert row["min_diff"] == pytest.approx(-0.03) and row["max_diff"] == pytest.approx(-0.01)
    assert "pvalue" not in " ".join(ps.columns)


def test_tables_include_test_results_and_export(frozen, tmp_path: Path) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    evaluate_selections(sel, test_yaml, device="cpu", val_fn=FakeVal(), campaign_dir=campaign_dir, git_fn=git)
    data = load_campaign(campaign_dir, tmp_path / "results")
    tables = build_tables(data)
    assert (
        tables["runs"]["test_mask_map50_95"].eq(0.1).all() and tables["runs"]["test_mask_map50"].eq(0.2).all()
    )
    paper = tables["summary_paper"].set_index("Method")
    assert paper.loc["LLM + reflection", "Val mAP50-95"] == "0.445 ± 0.007"
    written = export_tables(tables, tmp_path / "tables")
    tex = (tmp_path / "tables" / "summary_paper.tex").read_text()
    assert r"\toprule" in tex and r"$\pm$" in tex and "LLM + reflection" in tex and r"\begin{table*}" in tex
    assert all(p.stat().st_size > 0 for p in written)
    for p in written:  # committable: no absolute paths, no weights
        assert str(tmp_path) not in p.read_text() and "best.pt" not in p.read_text()


def test_to_booktabs_escapes_and_formats() -> None:
    df = pd.DataFrame({"name": ["a_b & c%"], "x": [0.12345], "n": [3], "missing": [math.nan]})
    tex = to_booktabs(df, formats={"x": ".2f"})
    assert r"a\_b \& c\%" in tex and "0.12" in tex and " 3 " in tex and "--" in tex and r"\bottomrule" in tex


# ---------------------------------------------------------------- anytime curves


def test_best_so_far_hand_computed() -> None:
    # charged 100, 200 (failed), 50 -> scores become available at cumulative 100, 300, 350
    grid = [0, 50, 100, 299, 300, 350, 400]
    got = best_so_far([100, 300, 350], [0.2, None, 0.3], grid)
    np.testing.assert_allclose(got, [np.nan, np.nan, 0.2, 0.2, 0.2, 0.3, 0.3])
    np.testing.assert_allclose(
        best_so_far([10, 20], [0.5, 0.4], [5, 15, 25]), [np.nan, 0.5, 0.5]
    )  # never drops
    assert np.isnan(best_so_far([], [], [0, 1])).all()


def test_anytime_summary_hand_computed() -> None:
    trials = pd.DataFrame(
        {
            "method": ["tpe"] * 5,
            "repeat": [0, 0, 0, 1, 1],
            "trial_index": [0, 1, 2, 0, 1],
            "cum_gpu_end": [100, 300, 350, 150, 250],
            "val_mask_map50_95": [0.2, None, 0.3, 0.25, 0.1],
            "budget_total": [400] * 5,
        }
    )
    grid = np.array([0, 50, 100, 299, 300, 350, 400], dtype=float)
    per_run = anytime_per_run(trials, grid)
    r1 = per_run[per_run.repeat == 1]["best_val"].to_numpy()
    np.testing.assert_allclose(r1, [np.nan, np.nan, np.nan, 0.25, 0.25, 0.25, 0.25])
    s = anytime_summary(per_run).set_index("gpu_seconds")
    assert math.isnan(s.loc[100, "mean"])  # repeat 1 has no score yet -> no mean over a subset of runs
    assert s.loc[100, "n_with_score"] == 1
    assert (s.loc[299, "mean"], s.loc[299, "min"], s.loc[299, "max"]) == (pytest.approx(0.225), 0.2, 0.25)
    assert s.loc[350, "mean"] == pytest.approx(0.275) and s.loc[400, "max"] == 0.3


def test_anytime_on_campaign_excludes_references(campaign: Path, tmp_path: Path) -> None:
    data = load_campaign(campaign, tmp_path / "results")
    per_run = anytime_per_run(data.trials)
    assert set(per_run["method"]) == {"llm_reflection", "llm_no_reflection", "random", "tpe"}
    assert per_run["gpu_seconds"].max() == BUDGET
    final = per_run[per_run.gpu_seconds == BUDGET].set_index(["method", "repeat"])["best_val"]
    table = run_table(data.runs, data.trials).set_index(["method", "repeat"])
    for key, value in final.items():  # the curve ends at the selected model's score
        assert value == pytest.approx(table.loc[key, "selected_val_map"])


def test_anytime_counts_search_runs_without_trials(campaign: Path, tmp_path: Path) -> None:
    """A search with zero trials (e.g. the agent stopped at once) stays in the curves as all-NaN, so the
    method's mean never silently averages over the runs that happened to train something."""
    run_dir = campaign / "tpe" / "r2"
    write_json(
        run_dir / "search_result.json",
        SearchResult(
            campaign_id=CID, method="tpe", repeat=2, sampler_seed=3000, selected_trial_id=None,
            selected_config=None, selected_val_mask_map50_95=None, selected_weights_path=None,
            selected_weights_sha256=None, n_trials=0, n_scored=0, n_failed=0, n_rejected=0,
            gpu_seconds_used=0.0, overrun_seconds=0.0, llm=LLMUsage(), wall_seconds=1.0,
            stop_reason="searcher_stop",
        ),
    )  # fmt: skip
    write_json(run_dir / "ledger.json", {"total": BUDGET, "spent": 0.0})
    write_manifest(run_dir, "tpe", 2)
    data = load_campaign(campaign, tmp_path / "results")
    per_run = anytime_per_run(data.trials, runs=data.runs)
    empty = per_run[(per_run.method == "tpe") & (per_run.repeat == 2)]
    assert (
        len(empty) == len(per_run[(per_run.method == "tpe") & (per_run.repeat == 0)])
        and empty["best_val"].isna().all()
    )
    summary = build_tables(data)["anytime_summary"]
    tpe = summary[summary.method == "tpe"]
    assert (tpe["n_runs"] == 3).all() and tpe["mean"].isna().all()  # no mean until EVERY run has a score
    other = summary[summary.method == "random"]
    assert (other["n_runs"] == 2).all() and other["mean"].notna().any()
    assert (anytime_summary(anytime_per_run(data.trials)).query("method == 'tpe'")["n_runs"] == 2).all()
    assert len(plots.make_all_figures(data, tmp_path / "figs", dimensions=None)) == 10


# ---------------------------------------------------------------- decision quality and trace


def test_decision_quality_numbers(campaign: Path, tmp_path: Path) -> None:
    data = load_campaign(campaign, tmp_path / "results")
    dq = decision_quality(data.runs, data.trials, data.events, data.transcripts).set_index(
        ["method", "repeat"]
    )
    assert "ref_defaults" not in dq.index.get_level_values(0)
    r = dq.loc[("llm_reflection", 0)]
    assert (
        r.decisions == 5
        and r.proposal_failures == 1
        and r.duplicate_attempts == 1
        and r.runner_rejections == 1
    )
    assert r.invalid_actions_per_decision == pytest.approx(0.2) and r.repairs_per_decision == pytest.approx(
        0.2
    )
    assert r.check_config_rate == pytest.approx(1 / 3) and r.check_config_calls == 1
    assert (r.hyp_yes, r.hyp_no, r.hyp_unclear) == (1, 1, 1)
    assert r.truncated_fraction == pytest.approx(1 / 3) and r.budget_utilisation == pytest.approx(1.0)
    # calibration on COMPLETED trials only (t00, t01); the truncated t02 is reported separately
    assert r.calib_n == 2 and r.calib_mae == pytest.approx(0.035) and math.isnan(r.calib_spearman)  # n < 3
    assert r.calib_trunc_n == 1 and r.calib_trunc_mae == pytest.approx(0.05)
    assert r.reflection_failures == 1 and math.isnan(r.tpe_duplicate_suggestions)  # from the manifest
    assert dq.loc[("tpe", 0)].tpe_duplicate_suggestions == 4 and math.isnan(
        dq.loc[("tpe", 0)].reflection_failures
    )
    rnd = dq.loc[("random", 1)]
    assert rnd.budget_utilisation == pytest.approx(500 / 600) and math.isnan(rnd.invalid_actions_per_decision)
    assert rnd.failed_fraction == pytest.approx(1 / 3) and rnd.calib_n == 0 and rnd.batch_reduced_trials == 0
    summary = decision_quality_summary(dq.reset_index(), data.trials).set_index("method")
    # pooled over repeats, completed only: |0.35-0.40|, |0.32-0.30|, |0.40-0.42|, |0.45-0.44| (OOM unscored)
    assert summary.loc["llm_reflection", "calib_n"] == 4
    assert summary.loc["llm_reflection", "calib_mae"] == pytest.approx(0.025)
    assert summary.loc["llm_reflection", "calib_trunc_n"] == 1  # |0.50-0.45|
    assert (
        summary.loc["llm_no_reflection", "calib_trunc_n"] == 1
        and summary.loc["tpe", "tpe_duplicate_suggestions"] == 3
    )
    assert calibration(data.trials)["status"].eq("completed").all()
    assert list(decision_quality_paper(summary.reset_index())["Method"])[:2] == [
        "LLM + reflection",
        "LLM, no reflection",
    ]


def test_spearman_and_calibration_edge_cases() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3])) and math.isnan(spearman([1, 2], [1, 2]))  # undefined
    empty = pd.DataFrame(
        columns=["method", "repeat", "trial_index", "scored", "expected_val_map", "val_mask_map50_95"]
    )
    assert calibration(empty).empty


def test_trace_markdown_and_latex(campaign: Path, tmp_path: Path) -> None:
    data = load_campaign(campaign, tmp_path / "results")
    md, tex = render_trace(data.trials, "llm_reflection", 1)
    assert "| Trial | Config | Hypothesis | Expected | Achieved | Lesson |" in md
    assert "s/640/20ep/lr0.003/default" in md and "failed_oom" in md and "0.440" in md and "Lesson 2" in md
    assert "…" in md and "x" * 150 not in md  # long hypotheses are cut
    assert r"\begin{table*}" in tex and r"\ldots{}" in tex and "…" not in tex
    md0, _ = render_trace(data.trials, "llm_reflection", 0)
    assert "0.450 (trunc.)" in md0
    assert shorten("a\nb  c", 50) == "a b c" and shorten(None, 5) == "" and len(shorten("y" * 30, 10)) == 10


# ---------------------------------------------------------------- figures


def _assert_figures(paths: list[Path]) -> None:
    assert sorted(p.suffix for p in paths) == [".pdf", ".png"]
    for p in paths:
        head = p.read_bytes()[:8]
        assert p.stat().st_size > 1000 and (head.startswith(b"%PDF") or head.startswith(b"\x89PNG"))


def test_every_figure_writes_pdf_and_png(frozen, tmp_path: Path) -> None:
    sel, test_yaml, git = frozen
    campaign_dir = sel.parents[2] / "campaigns" / CID
    data = load_campaign(campaign_dir, tmp_path / "results")
    out = tmp_path / "figs"
    table = run_table(data.runs, data.trials, data.test)
    _assert_figures(
        plots.plot_anytime(anytime_summary(anytime_per_run(data.trials)), out / "f1", budget=BUDGET)
    )
    _assert_figures(plots.plot_val_vs_test(table, out / "f2_val_only"))
    _assert_figures(plots.plot_calibration(data.trials, out / "f3"))
    _assert_figures(plots.plot_budget_use(data.trials, out / "f4", budget=BUDGET))
    dims = {"model": ["yolov8n-seg", "yolov8s-seg"], "imgsz": [512, 640], "epochs": [10, 20, 30],
            "lr0": [0.0003, 0.001, 0.003], "augmentation_profile": ["light", "default", "heavy"]}  # fmt: skip
    _assert_figures(plots.plot_explored_configs(data.trials, out / "f5", dimensions=dims))
    evaluate_selections(sel, test_yaml, device="cpu", val_fn=FakeVal(), campaign_dir=campaign_dir, git_fn=git)
    data = load_campaign(campaign_dir, tmp_path / "results")
    _assert_figures(plots.plot_val_vs_test(run_table(data.runs, data.trials, data.test), out / "f2"))
    assert len(plots.make_all_figures(data, out / "all", dimensions=dims)) == 10
    # without LLM runs the calibration figure still renders (with a note) instead of crashing
    _assert_figures(plots.plot_calibration(data.trials[data.trials.method == "random"], out / "f3_empty"))


def test_method_colours_are_fixed_and_distinct() -> None:
    colours = [plots.METHOD_STYLE[m][0] for m in ("llm_reflection", "llm_no_reflection", "random", "tpe")]
    markers = [plots.METHOD_STYLE[m][1] for m in plots.METHOD_STYLE]
    assert len(set(colours)) == 4 and len(set(markers)) == len(markers)


def test_scripts_smoke(campaign: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    freeze = runpy.run_path(str(ROOT / "scripts" / "freeze_selections.py"), run_name="freeze")
    # the synthetic campaign has 2 of the 3 planned repeats: refused unless --allow-missing (dev campaign)
    assert freeze["main"](["--campaign", str(campaign), "--results-dir", "results"]) == 1
    assert freeze["main"](["--campaign", str(campaign), "--results-dir", "results", "--allow-missing"]) == 0
    assert len(read_json(tmp_path / "results" / CID / "selections.json")["missing_runs"]) == 6
    figures = runpy.run_path(str(ROOT / "scripts" / "make_figures.py"), run_name="figures")
    assert figures["main"](["--campaign", str(campaign), "--results-dir", "results"]) == 0
    assert len(list((tmp_path / "results" / CID / "figures").glob("*.pdf"))) == 5
    tables = tmp_path / "results" / CID / "tables"
    assert (tables / "decision_quality_paper.tex").exists() and (
        tables / "trace_llm_reflection_r0.md"
    ).exists()
    evaluate = runpy.run_path(str(ROOT / "scripts" / "evaluate_test.py"), run_name="evaluate")
    monkeypatch.delenv("CILIA_TEST_YAML", raising=False)
    assert evaluate["main"](["--campaign", str(campaign), "--results-dir", "results", "--device", "cpu"]) == 1
