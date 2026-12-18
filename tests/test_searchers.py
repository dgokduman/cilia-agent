"""Tests for the mock trainer, the baseline searchers (random, TPE) and the reference loader.

All numbers produced by MockTrainer are synthetic; these tests check mechanics, not results."""

from __future__ import annotations

from pathlib import Path

import pytest
from optuna.trial import TrialState

from cilia_agent.core.budget import BudgetLedger
from cilia_agent.core.protocols import Searcher, Trainer
from cilia_agent.core.runner import run_fixed, run_search, sampler_seed
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.store import read_jsonl
from cilia_agent.core.types import (
    BudgetEntry,
    BudgetSnapshot,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)
from cilia_agent.searchers.fixed import load_references
from cilia_agent.searchers.random_search import RandomSearcher
from cilia_agent.searchers.tpe import TPESearcher
from cilia_agent.trainers.mock import MockTrainer

ROOT = Path(__file__).resolve().parents[1]
SNAP = BudgetSnapshot(total=1800, spent=0, remaining=1800, min_trial=90, n_trials=0, n_rejected=0)


@pytest.fixture
def space() -> SearchSpace:
    return SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")


@pytest.fixture
def tiny() -> SearchSpace:
    """4 configs, small enough to exhaust quickly."""
    return SearchSpace(
        {
            "model": ("yolov8n-seg", "yolov8s-seg"),
            "imgsz": (512,),
            "epochs": (10, 20),
            "lr0": (0.001,),
            "augmentation_profile": ("light",),
        }
    )


def _cfg(model="yolov8n-seg", imgsz=512, epochs=10, lr0=0.001, aug="light") -> TrialConfig:
    return TrialConfig(model=model, imgsz=imgsz, epochs=epochs, lr0=lr0, augmentation_profile=aug)


def _record(cfg: TrialConfig, i: int, value: float | None) -> TrialRecord:
    status = TrialStatus.COMPLETED if value is not None else TrialStatus.FAILED_OOM
    return TrialRecord(
        campaign_id="c",
        method="test",
        repeat=0,
        trial_index=i,
        trial_id=f"t{i:02d}",
        seed=i,
        trainer_kind="mock",
        config=cfg,
        result=TrainResult(status=status, gpu_seconds=1.0, val_mask_map50_95=value),
        budget=BudgetEntry(
            total_gpu_seconds=1,
            granted_gpu_seconds=1,
            charged_gpu_seconds=1,
            remaining_before=1,
            remaining_after=0,
            overrun_seconds=0,
        ),
        started_at="x",
        ended_at="y",
        wall_seconds=0,
    )


def _search(
    searcher, space: SearchSpace, out: Path, budget: float = 1800, min_trial: float = 90, trainer=None
):
    records: list[TrialRecord] = []
    res = run_search(
        searcher,
        trainer or MockTrainer(),
        space,
        BudgetLedger(budget, min_trial_seconds=min_trial),
        campaign_id="demo",
        method=searcher.method,
        repeat=0,
        seed_base=1000,
        out_dir=out,
        on_trial=records.append,
    )
    return res, records


# ---------------------------------------------------------------- MockTrainer


def test_mock_completed_curve_and_determinism(tmp_path: Path) -> None:
    trainer = MockTrainer()
    assert isinstance(trainer, Trainer)
    cfg = _cfg()  # cheapest cell: 20 + 10 * 5.5 = 75 s
    r = trainer.run_trial(cfg, 1800, 7, trial_dir=tmp_path, overrides={"batch": 8})
    assert r.status is TrialStatus.COMPLETED and r.gpu_seconds == 75 and r.epochs_completed == 10
    assert [p.epoch for p in r.curve] == list(range(1, 11))
    maps = [p.val_mask_map50_95 for p in r.curve]
    losses = [p.train_seg_loss for p in r.curve]
    assert maps == sorted(maps) and losses == sorted(losses, reverse=True)
    assert r.val_mask_map50_95 == maps[-1] and r.val_box_map50_95 > r.val_mask_map50_95
    assert r.val_mask_map50 == pytest.approx(2.2 * r.val_mask_map50_95, abs=1e-3)
    assert r.applied_args["batch"] == 8 and r.applied_args["lr0"] == 0.001 and r.weights_path is None
    assert trainer.run_trial(cfg, 1800, 7, trial_dir=tmp_path, overrides={"batch": 8}) == r
    assert trainer.run_trial(cfg, 1800, 8, trial_dir=tmp_path).val_mask_map50_95 != r.val_mask_map50_95
    exact = MockTrainer(noise_sd=0).run_trial(cfg, 1800, 7, trial_dir=tmp_path)
    assert exact.val_mask_map50_95 == round(MockTrainer().expected_score(cfg), 4)


def test_mock_truncation_honours_grant(tmp_path: Path) -> None:
    trainer = MockTrainer()
    cfg = _cfg("yolov8s-seg", 640, 30)  # full cost 20 + 30 * 16 = 500 s
    full = trainer.run_trial(cfg, 1800, 3, trial_dir=tmp_path)
    cut = trainer.run_trial(cfg, 200, 3, trial_dir=tmp_path)
    assert full.status is TrialStatus.COMPLETED and full.gpu_seconds == 500
    assert cut.status is TrialStatus.TRUNCATED and cut.epochs_completed == 11  # floor((200 - 20) / 16)
    assert cut.gpu_seconds == 20 + 11 * 16 <= 200
    assert cut.curve == full.curve[:11]  # same run, stopped early
    assert cut.val_mask_map50_95 == cut.curve[-1].val_mask_map50_95 < full.val_mask_map50_95
    assert trainer.run_trial(_cfg(), 75, 0, trial_dir=tmp_path).status is TrialStatus.COMPLETED  # exact fit


def test_mock_timeout_and_oom(tmp_path: Path) -> None:
    cfg = _cfg("yolov8s-seg", 640, 30)
    t = MockTrainer().run_trial(cfg, 30, 0, trial_dir=tmp_path)  # 20 s overhead + 16 s epoch > 30 s
    assert (
        t.status is TrialStatus.TIMEOUT
        and t.gpu_seconds == 30
        and t.val_mask_map50_95 is None
        and not t.curve
    )
    oom = MockTrainer(oom_keys={cfg.key()})
    o = oom.run_trial(cfg, 1800, 0, trial_dir=tmp_path)
    assert o.status is TrialStatus.FAILED_OOM and o.error == "oom" and o.gpu_seconds == 20
    assert o.val_mask_map50_95 is None and o.epochs_completed == 0
    assert oom.run_trial(cfg, 5, 0, trial_dir=tmp_path).gpu_seconds == 5
    assert oom.run_trial(_cfg(), 1800, 0, trial_dir=tmp_path).status is TrialStatus.COMPLETED


def test_mock_surface_shape(tmp_path: Path, space: SearchSpace) -> None:
    trainer = MockTrainer()
    score = {c: trainer.expected_score(c) for c in space.all_configs()}
    costs = [trainer.run_trial(c, 1e6, 0, trial_dir=tmp_path).gpu_seconds for c in space.all_configs()]
    assert min(costs) == 75 and max(costs) == 500
    assert 0.12 < min(score.values()) and max(score.values()) < 0.42
    for c, s in score.items():
        assert score[c.model_copy(update={"model": "yolov8s-seg"})] >= s  # s >= n
        assert score[c.model_copy(update={"imgsz": 640})] >= s
        assert score[c.model_copy(update={"lr0": 0.001})] >= s
    for model in ("yolov8n-seg", "yolov8s-seg"):
        by_aug = {
            a: [score[_cfg(model, 640, e, 0.001, a)] for e in (10, 20, 30)]
            for a in ("light", "default", "heavy")
        }
        assert max(by_aug, key=lambda a: by_aug[a][0]) == "light"  # light best at 10 epochs
        assert max(by_aug, key=lambda a: by_aug[a][2]) == "heavy"  # heavy best at 30 epochs
        assert by_aug["heavy"] == sorted(by_aug["heavy"])  # more epochs help


# ---------------------------------------------------------------- RandomSearcher


def test_random_without_replacement_until_exhausted(space: SearchSpace) -> None:
    searcher = RandomSearcher(space, seed=0)
    assert isinstance(searcher, Searcher)
    history: list[TrialRecord] = []
    for i in range(space.size):
        p = searcher.propose(history, SNAP)
        assert p is not None and p.plan is None
        assert p.config.key() not in {r.config.key() for r in history}
        history.append(_record(p.config, i, 0.2))
    assert searcher.propose(history, SNAP) is None


def test_random_deterministic_by_seed(space: SearchSpace) -> None:
    def first_configs(seed: int) -> list[str]:
        searcher, history = RandomSearcher(space, seed=seed), []
        for i in range(8):
            history.append(_record(searcher.propose(history, SNAP).config, i, 0.2))
        return [r.config.key() for r in history]

    assert first_configs(1000) == first_configs(1000) != first_configs(2000)


# ---------------------------------------------------------------- TPESearcher


def test_tpe_answers_duplicates_from_history(tiny: SearchSpace) -> None:
    tried = [_cfg(), _cfg(epochs=20), _cfg("yolov8s-seg")]
    history = [_record(tried[0], 0, 0.20), _record(tried[1], 1, 0.25), _record(tried[2], 2, None)]
    searcher = TPESearcher(tiny, seed=0)
    p = searcher.propose(history, SNAP)
    assert p.config == _cfg("yolov8s-seg", epochs=20)  # the only untried config
    assert searcher.n_duplicates >= 1  # seed 0 hits at least one duplicate first
    outcome = {r.config.key(): r.result.val_mask_map50_95 for r in history}
    *answered, pending = searcher.study.trials
    assert len(answered) == searcher.n_duplicates and pending.state is TrialState.RUNNING
    for t in answered:
        value = outcome[TrialConfig(**t.params).key()]
        assert (t.state, t.value) == (
            (TrialState.COMPLETE, value) if value is not None else (TrialState.FAIL, None)
        )
    searcher.observe(_record(p.config, 3, 0.3))
    assert searcher.study.trials[-1].state is TrialState.COMPLETE and searcher.study.trials[-1].value == 0.3


def test_tpe_fallback_enqueues_untried_config(tiny: SearchSpace) -> None:
    history = [_record(_cfg(), 0, 0.2), _record(_cfg(epochs=20), 1, 0.25)]
    searcher = TPESearcher(tiny, seed=0)
    searcher.max_duplicate_asks = 0  # force the fallback
    p = searcher.propose(history, SNAP)
    assert p.config.key() not in {r.config.key() for r in history} and searcher.n_fallbacks == 1
    assert searcher.study.trials[-1].params == p.config.model_dump()  # Optuna saw what we train
    searcher.observe(_record(p.config, 2, 0.31))
    assert [t.state for t in searcher.study.trials] == [TrialState.COMPLETE]


def test_tpe_fail_and_rejection_handling(tiny: SearchSpace) -> None:
    searcher = TPESearcher(tiny, seed=1)
    history: list[TrialRecord] = []
    p = searcher.propose(history, SNAP)
    searcher.observe(_record(p.config, 0, None))  # e.g. OOM -> FAIL
    assert searcher.study.trials[-1].state is TrialState.FAIL
    history.append(_record(p.config, 0, None))
    p2 = searcher.propose(history, SNAP)
    assert p2.config != p.config  # a failed config counts as tried
    searcher.on_rejected(p2, ["rejected by runner"])
    assert searcher.study.trials[-1].state is TrialState.FAIL and searcher.rejected
    p3 = searcher.propose(history, SNAP)
    with pytest.raises(RuntimeError):
        searcher.observe(_record(next(c for c in tiny.all_configs() if c != p3.config), 1, 0.2))
    assert all(t.state is not TrialState.RUNNING for t in searcher.study.trials[:-1])  # one pending at most


def test_tpe_deterministic_by_seed(tmp_path: Path, space: SearchSpace) -> None:
    def run(seed: int, name: str) -> list[str]:
        _, records = _search(TPESearcher(space, seed=seed), space, tmp_path / name)
        return [r.config.key() for r in records]

    assert run(1000, "a") == run(1000, "b") != run(2000, "c")


@pytest.mark.parametrize("make", [RandomSearcher, TPESearcher])
def test_searchers_exhaust_small_space_without_repeats(tmp_path: Path, tiny: SearchSpace, make) -> None:
    res, records = _search(make(tiny, seed=5), tiny, tmp_path, budget=10_000, min_trial=1)
    assert res.stop_reason == "searcher_stop" and res.n_rejected == 0
    assert sorted(r.config.key() for r in records) == sorted(c.key() for c in tiny.all_configs())


# ---------------------------------------------------------------- end to end with the shared runner


@pytest.mark.parametrize("make", [RandomSearcher, TPESearcher])
def test_run_search_end_to_end(tmp_path: Path, space: SearchSpace, make) -> None:
    searcher = make(space, seed=sampler_seed(1000, 0))
    res, records = _search(searcher, space, tmp_path)
    assert res.gpu_seconds_used <= 1800 and res.overrun_seconds == 0
    assert (
        res.n_trials == len(records) >= 3 and res.n_rejected == 0
    )  # runner rejects duplicates -> none proposed
    assert res.stop_reason == "budget_exhausted" and 1800 - res.gpu_seconds_used < 90
    assert len({r.config.key() for r in records}) == len(records)
    best = max((r for r in records if r.scored), key=lambda r: r.result.val_mask_map50_95)
    assert res.selected_trial_id == best.trial_id
    assert res.selected_val_mask_map50_95 == best.result.val_mask_map50_95
    assert len(list(read_jsonl(tmp_path / "trials.jsonl"))) == len(records)


# ---------------------------------------------------------------- references


def test_load_references_and_run_fixed(tmp_path: Path, space: SearchSpace) -> None:
    refs = load_references(ROOT / "configs" / "references.yaml")
    assert list(refs) == ["ref_defaults", "ref_manual"]
    d, m = refs["ref_defaults"], refs["ref_manual"]
    assert d.config.epochs == 50 and d.overrides == {"optimizer": "auto"} and d.seeds == [0, 1, 2]
    assert m.overrides == {} and "approximate" in m.notes
    assert space.validate(d.config.model_dump())[0] is None  # outside the grid on purpose
    rec = run_fixed(
        MockTrainer(),
        m.config,
        campaign_id="demo",
        method=m.name,
        repeat=0,
        seed=m.seeds[0],
        out_dir=tmp_path,
        cap_seconds=3600,
        overrides=m.overrides,
    )
    assert rec.result.status is TrialStatus.COMPLETED and rec.result.gpu_seconds == 20 + 50 * 16


def test_load_references_rejects_typos(tmp_path: Path) -> None:
    bad = tmp_path / "refs.yaml"
    cfg = "{model: yolov8s-seg, imgsz: 640, epochs: 50, lr0: 0.01, augmentation_profile: default}"
    bad.write_text(f"seeds: [0]\nref_defaults:\n  config: {cfg}\n  overides: {{optimizer: auto}}\n")
    with pytest.raises(ValueError, match="overides"):
        load_references(bad)
    bad.write_text(f"seeds: [0]\nref_other:\n  config: {cfg}\n")
    with pytest.raises(ValueError, match="unknown reference"):
        load_references(bad)
