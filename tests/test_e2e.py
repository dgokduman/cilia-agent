"""End-to-end: campaign layer -> run directories -> freeze -> aggregate -> figures, plus the live check.

The fast tests use MockTrainer (SYNTHETIC scores) and the scripted stand-in LLM, so the whole pipeline runs
in seconds; they check that what the campaign writes is exactly what eval/analysis read. The ``ollama``
test runs one llm_reflection search with the real local model on MockTrainer (pytest -m ollama -s).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from cilia_agent import campaign as campaign_module
from cilia_agent.agent.cost_model import CostModel
from cilia_agent.agent.llm_client import FakeLLMClient, LLMError
from cilia_agent.agent.scripted import scripted_client
from cilia_agent.analysis.decision_quality import decision_quality
from cilia_agent.analysis.trace import render_trace
from cilia_agent.campaign import (
    CAMPAIGN_FINGERPRINT_FILE,
    CONFIG_DIR,
    SPACE_FILE,
    CampaignConfig,
    CampaignError,
    CampaignMismatch,
    DirtyTree,
    GPUBusy,
    GuardedTrainer,
    RunIncomplete,
    TrainerBroken,
    block_plan,
    build_client,
    build_searcher,
    build_trainer,
    campaign_fingerprint,
    check_campaign,
    dev_campaign_id,
    load_config,
    run_campaign,
    run_one,
    run_reference,
    run_state,
    with_overrides,
)
from cilia_agent.core.runner import sampler_seed, trial_seed
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.store import read_json, read_jsonl
from cilia_agent.core.types import SEARCH_METHODS, TrainResult, TrialRecord, TrialStatus
from cilia_agent.data.fingerprint import canonical_sha256
from cilia_agent.eval.aggregate import build_tables, load_campaign
from cilia_agent.eval.freeze import FreezeError, find_search_results, freeze_selections, load_selections
from cilia_agent.eval.plots import make_all_figures
from cilia_agent.searchers.fixed import load_references
from cilia_agent.trainers.mock import MockTrainer

ROOT = Path(__file__).resolve().parents[1]
LLM = ("llm_reflection", "llm_no_reflection")


@pytest.fixture(scope="module")
def base() -> CampaignConfig:
    return load_config()


@pytest.fixture(scope="module")
def space() -> SearchSpace:
    return SearchSpace.from_yaml(SPACE_FILE)


@pytest.fixture(scope="module")
def mock_campaign(tmp_path_factory: pytest.TempPathFactory, base: CampaignConfig, space: SearchSpace):
    """4 methods x 2 repeats + both references x 2 seeds, written by the campaign layer."""
    root = tmp_path_factory.mktemp("e2e")
    cfg = with_overrides(base, trainer="mock")
    cid = dev_campaign_id(cfg, base, space, deviations={"llm": "scripted"})
    logs: list[str] = []
    trainer = build_trainer(cfg)
    results = run_campaign(
        cfg,
        space=space,
        trainer=trainer,
        campaign_id=cid,
        repeats=2,
        client=scripted_client(space),
        campaigns_dir=root / "campaigns",
        log=logs.append,
    )
    for ref in load_references(CONFIG_DIR / "references.yaml").values():
        for k in range(2):
            run_reference(
                ref,
                k,
                cfg=cfg,
                trainer=trainer,
                campaign_id=cid,
                campaigns_dir=root / "campaigns",
                log=logs.append,
            )
    return SimpleNamespace(
        root=root, cfg=cfg, cid=cid, dir=root / "campaigns" / cid, results=results, logs=logs
    )


def _records(run_dir: Path) -> list[TrialRecord]:
    return [TrialRecord.model_validate(r) for r in read_jsonl(run_dir / "trials.jsonl")]


# ------------------------------------------------------------------------------------------- layout
def test_campaign_layout_seeds_and_block_order(mock_campaign, base: CampaignConfig) -> None:
    c = mock_campaign
    assert c.cid.startswith(f"{base.campaign_id}_mock_")  # never the real campaign's directory
    assert len(c.results) == 8
    order = {}
    for method in SEARCH_METHODS:
        for r in (0, 1):
            d = c.dir / method / f"r{r}"
            for name in (
                "trials.jsonl",
                "events.jsonl",
                "ledger.json",
                "search_result.json",
                "manifest.json",
            ):
                assert (d / name).is_file(), f"{method}/r{r}/{name}"
            assert (d / "llm_transcript.jsonl").is_file() == (method in LLM)
            m = read_json(d / "manifest.json")
            assert m["status"] == "complete" and m["trainer_kind"] == "mock" and m["kind"] == "search"
            assert m["sampler_seed"] == sampler_seed(base.seed_base, r) and m["space_size"] == 108
            assert set(m["config_sha256"]) >= {"campaign.yaml", "search_space.yaml", "fixed_train_args.yaml"}
            assert (m["llm"] is not None) == (method in LLM)
            order[(r, m["block_position"])] = method
            sr = read_json(d / "search_result.json")
            assert sr["gpu_seconds_used"] <= base.budget_gpu_seconds and sr["overrun_seconds"] == 0
            records = _records(d)
            assert [x.seed for x in records] == [
                trial_seed(base.seed_base, r, i) for i in range(len(records))
            ]
            for rec in records:
                if rec.scored:  # placeholder weights so freeze can check hashes
                    assert Path(rec.result.weights_path).is_file()
            if method == "llm_reflection":
                assert all(x.reflection for x in records)
            if method == "llm_no_reflection":
                assert all(x.reflection is None for x in records)
                kinds = {e["kind"] for e in read_jsonl(d / "llm_transcript.jsonl")}
                assert kinds == {"decision"}  # the ablation makes no reflection calls
    assert [order[(0, i)] for i in range(4)] == base.methods
    assert [order[(1, i)] for i in range(4)] == [*base.methods[1:], base.methods[0]]
    for ref in ("ref_defaults", "ref_manual"):
        for k in (0, 1):
            m = read_json(c.dir / ref / f"r{k}" / "manifest.json")
            assert m["kind"] == "reference" and m["seed"] == k and m["status"] == "complete"


def test_campaign_fingerprint_written_once_and_shared_by_every_run(mock_campaign, base, space) -> None:
    c = mock_campaign
    raw = read_json(c.dir / CAMPAIGN_FINGERPRINT_FILE)
    fp = raw["fingerprint"]
    assert raw["dev_campaign"] is True and raw["fingerprint_sha256"] == canonical_sha256(fp)
    assert fp["trainer"] == "mock" and fp["dataset_id"] == base.dataset_id == "cilia_v1"
    assert fp["llm"]["task_description"] == base.llm.task_description and len(fp["code_sha256"]) == 64
    assert fp == campaign_fingerprint(c.cfg, space, build_trainer(c.cfg))  # nothing changed since
    manifests = [read_json(p) for p in c.dir.glob("*/r*/manifest.json")]
    assert len(manifests) == 12
    assert {m["campaign_fingerprint_sha256"] for m in manifests} == {raw["fingerprint_sha256"]}
    assert {m["dataset_id"] for m in manifests} == {"cilia_v1"} and all(m["data"] is None for m in manifests)
    tpe = read_json(c.dir / "tpe" / "r0" / "manifest.json")["summary"]
    assert isinstance(tpe["tpe_n_duplicates"], int) and tpe["n_batch_reduced"] == 0
    refl = read_json(c.dir / "llm_reflection" / "r0" / "manifest.json")["summary"]
    assert refl["n_reflection_failures"] == 0 and refl["tpe_n_duplicates"] is None


def test_eval_reads_what_the_campaign_writes(mock_campaign) -> None:
    c = mock_campaign
    results_dir = c.root / "results"
    with pytest.raises(FreezeError, match="planned run"):  # 2 of the 3 planned repeats
        freeze_selections(c.dir, results_dir)
    out = freeze_selections(c.dir, results_dir, allow_missing=True)  # a development campaign may
    cid, selections = load_selections(out)
    assert cid == c.cid and len(selections) == 12
    assert all(s.weights_path and not Path(s.weights_path).is_absolute() for s in selections)

    data = load_campaign(c.dir, results_dir)
    assert len(data.runs) == 12 and len(data.trials) == sum(r.n_trials for r in c.results) + 4
    tables = build_tables(data)
    assert set(tables["runs"]["method"]) == {*SEARCH_METHODS, "ref_defaults", "ref_manual"}
    dq = decision_quality(data.runs, data.trials, data.events, data.transcripts)
    llm_rows = dq[dq["method"].isin(LLM)]
    assert (llm_rows["check_config_rate"] == 1.0).all()  # the scripted agent checks before every trial
    assert (llm_rows["invalid_actions_per_decision"] == 0).all()
    assert dq[~dq["method"].isin(LLM)]["check_config_rate"].isna().all()
    md, tex = render_trace(data.trials, "llm_reflection", 0)
    assert "t00 is now a reference point" in md and "begin{table*}" in tex
    figures = make_all_figures(data, results_dir / c.cid / "figures", dimensions=None)
    assert figures and all(p.stat().st_size > 0 for p in figures)
    for p in (results_dir / c.cid).rglob("*"):  # results/ is committable: no absolute paths
        if p.suffix in (".json", ".csv", ".tex", ".md", ".jsonl"):
            assert str(c.root) not in p.read_text(encoding="utf-8"), p.name


# ------------------------------------------------------------------------------------------- resume
class CrashOnSecondTrial(MockTrainer):
    def __init__(self) -> None:
        super().__init__(write_weights=True)
        self.n = 0

    def run_trial(self, *args, **kwargs):
        self.n += 1
        if self.n == 2:
            raise RuntimeError("simulated power cut")
        return super().run_trial(*args, **kwargs)


def test_resume_skips_finished_refuses_partial_and_restarts(tmp_path: Path, base, space) -> None:
    cfg = with_overrides(base, trainer="mock")
    kw = dict(
        space=space, campaign_id="resume_test", campaigns_dir=tmp_path, methods=["random", "tpe"], repeats=1
    )
    logs: list[str] = []
    first = run_campaign(cfg, trainer=build_trainer(cfg), log=logs.append, **kw)
    trials = (tmp_path / "resume_test" / "random" / "r0" / "trials.jsonl").read_text()
    again = run_campaign(cfg, trainer=build_trainer(cfg), log=logs.append, **kw)
    assert again == first and sum("skip" in m for m in logs) == 2
    assert (tmp_path / "resume_test" / "random" / "r0" / "trials.jsonl").read_text() == trials

    with pytest.raises(RuntimeError, match="power cut"):  # crash inside a run -> half-finished directory
        run_one(
            "random",
            1,
            cfg=cfg,
            space=space,
            trainer=CrashOnSecondTrial(),
            campaign_id="resume_test",
            campaigns_dir=tmp_path,
            log=logs.append,
        )
    with pytest.raises(RunIncomplete, match="random/r1"):
        run_campaign(cfg, trainer=build_trainer(cfg), log=logs.append, **{**kw, "repeats": 2})
    assert not (tmp_path / "resume_test" / "tpe" / "r1").exists()  # refused before running anything
    run_campaign(cfg, trainer=build_trainer(cfg), log=logs.append, restart_run=True, **{**kw, "repeats": 2})
    aborted = list((tmp_path / "resume_test" / "_aborted").iterdir())
    assert len(aborted) == 1 and aborted[0].name.endswith("_random_r1")
    assert len(find_search_results(tmp_path / "resume_test")) == 4  # _aborted is invisible to eval

    with pytest.raises(CampaignMismatch, match="budget"):  # same campaign id, other settings
        run_one(
            "random",
            0,
            cfg=with_overrides(cfg, budget=900),
            space=space,
            trainer=build_trainer(cfg),
            campaign_id="resume_test",
            campaigns_dir=tmp_path,
            log=logs.append,
        )


def test_ollama_failure_mid_run_leaves_the_run_incomplete(tmp_path: Path, base, space) -> None:
    """3 proposal failures because the SERVER is down are not an agent result: the run must be redone."""
    cfg = with_overrides(base, trainer="mock")
    good = scripted_client(space).script[0]
    down = LLMError("cannot reach Ollama at http://127.0.0.1:11434: ConnectError")
    client = FakeLLMClient([good, good, good, down, down, down])  # 1 trial (check, run, reflect), then outage
    kw = dict(cfg=cfg, space=space, trainer=build_trainer(cfg), campaign_id="outage", campaigns_dir=tmp_path)
    with pytest.raises(CampaignError, match="Ollama server failed"):
        run_one("llm_reflection", 0, client=client, log=lambda _m: None, **kw)
    d = tmp_path / "outage" / "llm_reflection" / "r0"
    assert run_state(d) == "partial" and read_json(d / "manifest.json")["status"] == "llm_server_failure"
    assert len(_records(d)) == 1 and (d / "llm_transcript.jsonl").is_file()
    result = run_one(
        "llm_reflection", 0, client=scripted_client(space), restart_run=True, log=lambda _m: None, **kw
    )
    assert result.stop_reason == "budget_exhausted" and run_state(d) == "done"


def test_reflection_server_failure_makes_the_run_partial(tmp_path: Path, base, space) -> None:
    """A lesson lost to an Ollama outage breaks the reflection variant: the run must be redone."""
    cfg = with_overrides(base, trainer="mock")
    policy = scripted_client(space).script[0]
    down = LLMError("Ollama /api/chat did not answer within 300s")
    client = FakeLLMClient([policy, policy, down, *[policy] * 500])  # trial 1's reflection call fails
    kw = dict(
        cfg=cfg, space=space, trainer=build_trainer(cfg), campaign_id="refl_outage", campaigns_dir=tmp_path
    )
    with pytest.raises(CampaignError, match="Ollama server failed 1 time"):
        run_one("llm_reflection", 0, client=client, log=lambda _m: None, **kw)
    d = tmp_path / "refl_outage" / "llm_reflection" / "r0"
    manifest = read_json(d / "manifest.json")
    assert run_state(d) == "partial" and manifest["status"] == "llm_server_failure"
    assert manifest["summary"]["n_reflection_failures"] == 1 and manifest["summary"]["server_failures"] == 1
    errors = [e for e in read_jsonl(d / "llm_transcript.jsonl") if e["kind"] == "reflection" and e["error"]]
    assert len(errors) == 1
    result = run_one(
        "llm_reflection", 0, client=scripted_client(space), restart_run=True, log=lambda _m: None, **kw
    )
    assert run_state(d) == "done" and result.stop_reason == "budget_exhausted"
    assert read_json(d / "manifest.json")["summary"]["n_reflection_failures"] == 0


class HalvedBatch(MockTrainer):
    """Like Ultralytics after a first-epoch OOM: trial 1 trains with batch 8 instead of 16."""

    def __init__(self) -> None:
        super().__init__(write_weights=True)
        self.n = 0

    def run_trial(self, *args, **kwargs):
        r = super().run_trial(*args, **kwargs)
        self.n += 1
        effective = 8 if self.n == 2 else 16
        return r.model_copy(
            update={"applied_args": {**r.applied_args, "batch": 16, "effective_batch": effective}}
        )


def test_reduced_batch_is_recorded_and_warned(tmp_path: Path, base, space) -> None:
    cfg = with_overrides(base, trainer="mock")
    logs: list[str] = []
    run_one("random", 0, cfg=cfg, space=space, trainer=HalvedBatch(), campaign_id="batch",
            campaigns_dir=tmp_path, log=logs.append)  # fmt: skip
    summary = read_json(tmp_path / "batch" / "random" / "r0" / "manifest.json")["summary"]
    assert summary["n_batch_reduced"] == 1
    assert summary["batch_reduced"] == [{"trial_id": "random-r0-t01", "requested": 16, "effective": 8}]
    assert any(m.startswith("WARN batch/random/r0") and "8 < 16" in m for m in logs)


def test_campaign_fingerprint_guards(tmp_path: Path, base, space, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = with_overrides(base, trainer="mock")
    kw = dict(cfg=cfg, space=space, trainer=build_trainer(cfg), campaigns_dir=tmp_path, log=lambda _m: None)
    run_one("random", 0, campaign_id="fp", **kw)
    raw = read_json(tmp_path / "fp" / CAMPAIGN_FINGERPRINT_FILE)
    # a new run of the same campaign with other code, or a reference with another seed base: refused
    monkeypatch.setattr(campaign_module, "code_fingerprint", lambda: "0" * 64)
    with pytest.raises(CampaignMismatch, match="code_sha256"):
        run_one("tpe", 0, campaign_id="fp", **kw)
    monkeypatch.undo()
    ref = next(iter(load_references(CONFIG_DIR / "references.yaml").values()))
    with pytest.raises(CampaignMismatch, match="seed_base"):
        run_reference(ref, 0, **{**kw, "cfg": cfg.model_copy(update={"seed_base": 7})}, campaign_id="fp")
    with pytest.raises(CampaignMismatch, match="dataset_id"):
        run_campaign(cfg.model_copy(update={"dataset_id": "bbbc038_v1"}), **{k: v for k, v in kw.items() if k != "cfg"},
                     campaign_id="fp", methods=["random"], repeats=2)  # fmt: skip
    assert not (tmp_path / "fp" / "random" / "r1").exists()  # refused before anything ran
    assert read_json(tmp_path / "fp" / CAMPAIGN_FINGERPRINT_FILE) == raw  # never rewritten
    # runs from before the campaign fingerprint existed cannot be mixed in
    (tmp_path / "old" / "random" / "r0").mkdir(parents=True)
    with pytest.raises(CampaignMismatch, match="no campaign_fingerprint.json"):
        run_one("random", 1, campaign_id="old", **kw)


def test_real_campaign_needs_a_clean_tree(
    tmp_path: Path, base, space, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = with_overrides(base, trainer="mock")
    kw = dict(cfg=cfg, space=space, trainer=build_trainer(cfg), campaigns_dir=tmp_path, log=lambda _m: None)
    real_code_fingerprint = campaign_module.code_fingerprint
    monkeypatch.setattr(campaign_module, "_CLEAN_TREE_CHECKED", set())
    monkeypatch.setattr(campaign_module, "working_tree_changes", lambda repo=None: [" M src/x.py", "?? y"])
    with pytest.raises(DirtyTree, match="2 uncommitted change"):
        run_one("random", 0, campaign_id=base.campaign_id, **kw)
    with pytest.raises(DirtyTree):
        run_campaign(
            cfg, **{k: v for k, v in kw.items() if k != "cfg"}, campaign_id=base.campaign_id, repeats=1
        )
    assert not (tmp_path / base.campaign_id).exists()  # nothing written, not even the fingerprint
    run_one("random", 0, campaign_id="dev_dirty_ok", **kw)  # development ids are exempt
    monkeypatch.setattr(campaign_module, "working_tree_changes", lambda repo=None: None)
    with pytest.raises(DirtyTree, match="cannot read the git state"):
        run_one("random", 0, campaign_id=base.campaign_id, **kw)
    monkeypatch.setattr(campaign_module, "working_tree_changes", lambda repo=None: [])
    run_one("random", 0, campaign_id=base.campaign_id, **kw)
    assert read_json(tmp_path / base.campaign_id / CAMPAIGN_FINGERPRINT_FILE)["dev_campaign"] is False
    # checked once per process and campaign: a later edit outside the code (say, the paper) does not stop
    # the campaign at its next run...
    monkeypatch.setattr(campaign_module, "working_tree_changes", lambda repo=None: ["?? paper/notes.tex"])
    assert run_one("random", 0, campaign_id=base.campaign_id, **kw).n_trials > 0  # finished: skipped
    assert run_one("random", 1, campaign_id=base.campaign_id, **kw).n_trials > 0  # a new run starts
    # ...but an edit of the package code does: code_sha256 is recomputed for every run
    monkeypatch.setattr(campaign_module, "code_fingerprint", lambda: "f" * 64)
    with pytest.raises(CampaignMismatch, match="code_sha256"):
        run_one("tpe", 0, campaign_id=base.campaign_id, **kw)
    # a fresh process checks the tree again
    monkeypatch.setattr(campaign_module, "code_fingerprint", real_code_fingerprint)
    monkeypatch.setattr(campaign_module, "_CLEAN_TREE_CHECKED", set())
    with pytest.raises(DirtyTree):
        run_one("random", 2, campaign_id=base.campaign_id, **kw)


def test_data_content_enters_the_campaign_fingerprint(tmp_path: Path, base, space) -> None:
    """Moving the dataset keeps the fingerprint; changing one label file changes it."""

    def dataset(root: Path) -> Path:
        for split in ("train", "val"):
            for i in range(2):
                (root / "images" / split).mkdir(parents=True, exist_ok=True)
                (root / "labels" / split).mkdir(parents=True, exist_ok=True)
                (root / "images" / split / f"{split}{i}.png").write_bytes(bytes([i]) * 32)
                (root / "labels" / split / f"{split}{i}.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4\n")
        yml = root / "data.yaml"
        yml.write_text(
            f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames: {{0: cilia}}\n"
        )
        return yml

    cfg = with_overrides(base, trainer="ultralytics")
    a = build_trainer(cfg, data_yaml=dataset(tmp_path / "a"))
    b = build_trainer(cfg, data_yaml=dataset(tmp_path / "elsewhere" / "b"))
    fa, fb = campaign_fingerprint(cfg, space, a), campaign_fingerprint(cfg, space, b)
    assert fa == fb and fa["device"] == "mps" and len(fa["data"]) == 64 and "a" not in fa["data"]
    check_campaign(cfg, space, a, "data_fp", tmp_path / "campaigns", starting=True)  # writes the file
    (tmp_path / "elsewhere" / "b" / "labels" / "val" / "val1.txt").write_text("0 0.2 0.2 0.5 0.2 0.5 0.5\n")
    with pytest.raises(CampaignMismatch, match=r"\(data\)"):
        check_campaign(cfg, space, b, "data_fp", tmp_path / "campaigns", starting=True)
    (tmp_path / "a" / "images" / "val" / "val0.png").unlink()
    (tmp_path / "a" / "images" / "val" / "val1.png").unlink()
    with pytest.raises(CampaignError, match="split 'val' has no images"):
        campaign_fingerprint(cfg, space, a)


def test_task_description_reaches_the_agent_and_is_validated(base, space) -> None:
    searcher = build_searcher("llm_reflection", space, 0, base, client=scripted_client(space))
    assert searcher.task_description == base.llm.task_description
    bbbc = (
        "You choose training runs (trials) for a YOLOv8 instance segmentation model (Ultralytics) on a small "
        "single-class fluorescence/brightfield/histology microscopy dataset of cell nuclei with many small, dense "
        "objects."
    )
    raw = base.model_dump()
    other = CampaignConfig.model_validate(
        {**raw, "dataset_id": "bbbc038_v1", "llm": {**raw["llm"], "task_description": bbbc}}
    )
    assert other.llm.task_description == bbbc
    with pytest.raises(ValueError, match="path"):  # nothing path-like may reach the LLM
        CampaignConfig.model_validate(
            {**raw, "llm": {**raw["llm"], "task_description": "data in /Users/x/frames"}}
        )
    with pytest.raises(ValueError, match="dataset_id"):
        CampaignConfig.model_validate({k: v for k, v in raw.items() if k != "dataset_id"})


# ------------------------------------------------------------------------------------------- units
def test_block_plan_and_campaign_ids(base: CampaignConfig, space: SearchSpace) -> None:
    plan = block_plan(["a", "b", "c"], 4)
    assert [m for r, _, m in plan if r == 1] == ["b", "c", "a"]
    assert [m for r, _, m in plan if r == 3] == ["a", "b", "c"]
    assert dev_campaign_id(base, base, space) == base.campaign_id
    mock = dev_campaign_id(with_overrides(base, trainer="mock"), base, space)
    quick = dev_campaign_id(with_overrides(base, budget=300), base, space)
    scripted = dev_campaign_id(base, base, space, deviations={"llm": "scripted"})
    assert len({base.campaign_id, mock, quick, scripted}) == 4
    assert mock == dev_campaign_id(with_overrides(base, trainer="mock"), base, space)  # resumable
    with pytest.raises(ValueError, match="extra"):
        CampaignConfig.model_validate({**base.model_dump(), "budget_gpu_secs": 10})  # typo in the yaml


class FakeOllama:
    def __init__(self, loaded_for: int, *, down: bool = False) -> None:
        self.loaded_for, self.down, self.polls, self.unloaded = loaded_for, down, 0, []

    def loaded_models(self) -> list[str]:
        if self.down:
            raise LLMError("cannot reach Ollama")
        self.polls += 1
        return ["qwen3.5:9b-q4_K_M"] if self.polls <= self.loaded_for else []

    def unload(self, name: str) -> None:
        self.unloaded.append(name)


def _guard(ollama: FakeOllama, tmp_path: Path) -> GuardedTrainer:
    clock = {"t": 0.0}

    def sleep(s: float) -> None:
        clock["t"] += s

    return GuardedTrainer(
        MockTrainer(),
        ollama,
        log_path=tmp_path / "gpu_guard.jsonl",
        gpu_memory=lambda: [{"used_mib": 1}],
        sleep=sleep,
        clock=lambda: clock["t"],
    )


def test_gpu_guard_waits_unloads_and_refuses(tmp_path: Path, space: SearchSpace) -> None:
    cfg = next(iter(space.all_configs()))
    ollama = FakeOllama(loaded_for=8)
    g = _guard(ollama, tmp_path)
    assert g.kind == "mock"
    r = g.run_trial(cfg, 1800, 0, trial_dir=tmp_path / "trials" / "x-t00")
    assert r.val_mask_map50_95 is not None and ollama.unloaded == [
        "qwen3.5:9b-q4_K_M"
    ]  # asked to unload after 5 s
    line = next(read_jsonl(tmp_path / "gpu_guard.jsonl"))
    assert (
        line["trial_id"] == "x-t00"
        and line["waited_seconds"] == 8
        and line["gpu_memory"] == [{"used_mib": 1}]
    )
    with pytest.raises(GPUBusy):
        _guard(FakeOllama(loaded_for=10**6), tmp_path).ensure_gpu_free()
    assert _guard(FakeOllama(0, down=True), tmp_path).ensure_gpu_free()["ollama_reachable"] is False


class AlwaysCrashes:
    kind = "stub"

    def run_trial(self, config, max_gpu_seconds, seed, *, trial_dir, overrides=None) -> TrainResult:
        return TrainResult(
            status=TrialStatus.FAILED_ERROR, gpu_seconds=3.0, error="exception:FileNotFoundError"
        )


def test_broken_environment_stops_instead_of_filling_results(tmp_path: Path, base, space) -> None:
    g = GuardedTrainer(AlwaysCrashes(), FakeOllama(0), gpu_memory=lambda: None)
    cfg = next(iter(space.all_configs()))
    for _ in range(2):
        assert g.run_trial(cfg, 100, 0, trial_dir=tmp_path).status is TrialStatus.FAILED_ERROR
    with pytest.raises(TrainerBroken, match="3 trials in a row"):
        g.run_trial(cfg, 100, 0, trial_dir=tmp_path)
    with pytest.raises(CampaignError, match="not found"):  # a typo in the data path is not a built-in dataset
        build_trainer(base, "ultralytics", data_yaml=tmp_path / "nope" / "data.yaml")


# ------------------------------------------------------------------------------------------- scripts
def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scripts_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    camp = ["--trainer", "mock", "--fake-llm", "--campaigns-dir", str(tmp_path)]
    assert _script("run_search").main(["--method", "llm_reflection", *camp, "--budget", "600"]) == 0
    assert _script("run_campaign").main([*camp, "--methods", "random", "tpe", "--repeats", "1"]) == 0
    assert _script("run_references").main([*camp, "--refs", "ref_manual"]) == 0
    out = capsys.readouterr().out
    assert "llm_reflection" in out and "ref_manual" in out and "/r0" in out
    # every run script mirrors its console into campaigns/<cid>/logs/ (git-ignored), never the repo root
    logs = sorted(p.name.split("_2")[0] for p in tmp_path.glob("*/logs/*.log"))
    assert logs == ["run_campaign", "run_references", "run_search"]
    campaign_log = next(tmp_path.glob("*/logs/run_campaign_*.log")).read_text()
    assert "random r0 t00" in campaign_log and "done in" in campaign_log
    # a second campaign with other settings in the same directory is refused, and the refusal is logged
    assert _script("run_campaign").main([*camp, "--methods", "random", "--repeats", "1", "--campaign-id",
                                         next(tmp_path.glob("*/logs/run_campaign_*.log")).parents[1].name,
                                         "--budget", "900"]) == 1  # fmt: skip
    assert "ERROR" in capsys.readouterr().err

    pilot = tmp_path / "pilot.json"
    assert (
        _script("pilot_costs").main(
            ["--trainer", "mock", "--campaigns-dir", str(tmp_path), "--out", str(pilot)]
        )
        == 0
    )
    raw = read_json(pilot)
    assert raw["seconds_per_epoch"]["yolov8n-seg@512"] == 5.5 and math.isclose(raw["overhead_seconds"], 20.0)
    assert raw["suggested_min_trial_seconds"] == 75  # 20 s + 10 epochs x 5.5 s (cheapest config)
    assert CostModel.from_pilot(pilot).source == "pilot"
    assert (
        _script("pilot_costs").main(
            ["--trainer", "mock", "--campaigns-dir", str(tmp_path), "--out", str(pilot)]
        )
        == 1
    )

    assert _script("viva_demo").main(["--fake-llm", "--budget", "400", "--campaigns-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "hypothesis:" in out and "lesson:" in out and "[SYNTHETIC]" in out and "check_config" in out


# ------------------------------------------------------------------------------------------- live
@pytest.mark.ollama
def test_live_llm_reflection_on_mock_trainer(
    tmp_path: Path, base: CampaignConfig, space: SearchSpace
) -> None:
    """One full llm_reflection search (budget 1800 synthetic GPU s) with the real local model."""
    try:
        httpx.get(f"{base.llm.base_url}/api/version", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Ollama not reachable on loopback")
    client = build_client(base)
    try:
        client.verify_model()
    except LLMError as e:
        pytest.skip(str(e))
    cfg = with_overrides(base, trainer="mock")
    result = run_one(
        "llm_reflection",
        0,
        cfg=cfg,
        space=space,
        trainer=build_trainer(cfg),
        client=client,
        campaign_id="live_e2e",
        campaigns_dir=tmp_path,
        log=print,
    )
    d = tmp_path / "live_e2e" / "llm_reflection" / "r0"
    records = _records(d)
    transcript = list(read_jsonl(d / "llm_transcript.jsonl"))
    events = list(read_jsonl(d / "events.jsonl"))
    assert result.n_trials >= 3 and result.gpu_seconds_used <= cfg.budget_gpu_seconds
    assert len(transcript) >= result.llm.calls  # a final stop decision is only in the transcript
    assert all(r.plan and r.plan.hypothesis for r in records)
    assert (d / "gpu_guard.jsonl").is_file()  # guard ran before every trial with the real client

    latencies = [e["usage"]["wall_seconds"] + e["usage"]["load_seconds"] for e in transcript if e["usage"]]
    actions = [json.loads(e["response_content"]).get("action") for e in transcript if e["kind"] == "decision"]
    print(
        f"\n=== live e2e: {result.n_trials} trials, stop {result.stop_reason}, {result.gpu_seconds_used:.0f} GPU s"
    )
    print(
        f"decision calls {len(actions)} ({', '.join(actions)}); reflections {sum(e['kind'] == 'reflection' for e in transcript)}"
    )
    print(
        f"invalid actions {result.llm.invalid_actions}, repairs {result.llm.repairs}, rejected {result.n_rejected}, "
        f"proposal failures {sum(e['event'] == 'proposal_failed' for e in events)}"
    )
    print(
        f"latency per call: min {min(latencies):.1f} s, mean {sum(latencies) / len(latencies):.1f} s, max "
        f"{max(latencies):.1f} s; total LLM wall {sum(latencies):.0f} s; prompt tokens {result.llm.prompt_tokens}"
    )
    for r in records:
        exp = r.plan.expected_val_map
        print(
            f"t{r.trial_index:02d} {r.config.short():<28} expected {exp} got {r.result.val_mask_map50_95} "
            f"({r.result.status.value}) supported={r.hypothesis_supported}"
        )
        print(f"    H: {r.plan.hypothesis}")
        print(f"    L: {r.reflection}")
