from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from cilia_agent.core.budget import BudgetExhausted, BudgetLedger
from cilia_agent.core.protocols import ProposalFailed
from cilia_agent.core.runner import run_search, select_best, trial_seed
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.types import (
    BudgetSnapshot,
    Feedback,
    LLMUsage,
    Proposal,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def space() -> SearchSpace:
    return SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")


def test_space_size_and_validation(space: SearchSpace) -> None:
    assert space.size == 108
    cfg, errs = space.validate(
        {"model": "YOLOv8s-seg", "imgsz": 640.0, "epochs": "20", "lr0": 1e-3, "augmentation_profile": "light"}
    )
    assert errs == [] and cfg == TrialConfig(
        model="yolov8s-seg", imgsz=640, epochs=20, lr0=0.001, augmentation_profile="light"
    )
    cfg, errs = space.validate({"model": "yolov8m-seg", "imgsz": 700, "epochs": 20, "lr0": 0.5, "foo": 1})
    assert cfg is None
    joined = " ".join(errs)
    assert (
        "unknown keys ['foo']" in joined
        and "imgsz=700 not allowed" in joined
        and "missing 'augmentation_profile'" in joined
    )
    assert space.validate("not a dict")[0] is None


def test_space_sampling_and_enumeration(space: SearchSpace) -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = space.sample(rng)
        assert space.validate(c.model_dump())[0] == c
    assert len({c.key() for c in space.all_configs()}) == 108


def test_budget_ledger_rules() -> None:
    led = BudgetLedger(100, min_trial_seconds=30)
    g = led.grant()
    assert g == 100
    e = led.charge("t0", 80, g)
    assert e.remaining_after == 20 and e.overrun_seconds == 0
    assert not led.can_start()
    with pytest.raises(BudgetExhausted):
        led.grant()
    with pytest.raises(ValueError):
        led.charge("t0", 1, 1)
    led2 = BudgetLedger(100, min_trial_seconds=10)
    e2 = led2.charge("x", 130, 100)
    assert e2.overrun_seconds == 30 and led2.remaining == 0


def test_train_result_no_fabricated_scores() -> None:
    with pytest.raises(ValueError):
        TrainResult(status=TrialStatus.FAILED_OOM, gpu_seconds=5, val_mask_map50_95=0.3)
    with pytest.raises(ValueError):
        TrainResult(status=TrialStatus.COMPLETED, gpu_seconds=5)


def test_trial_record_forbids_test_fields() -> None:
    with pytest.raises(ValueError):
        TrialRecord.model_validate({"test_mask_map50_95": 0.5})


class _CostTrainer:
    kind = "mock"

    def __init__(self) -> None:
        self.calls: list[tuple[TrialConfig, float, int]] = []

    def run_trial(self, config, max_gpu_seconds, seed, *, trial_dir, overrides=None):
        self.calls.append((config, max_gpu_seconds, seed))
        cost = min(40.0, max_gpu_seconds)
        return TrainResult(
            status=TrialStatus.COMPLETED if cost == 40.0 else TrialStatus.TRUNCATED,
            gpu_seconds=cost,
            epochs_completed=config.epochs,
            val_mask_map50_95=0.1 + 0.001 * config.epochs + (0.05 if config.model == "yolov8s-seg" else 0.0),
            val_mask_map50=0.5,
        )


class _ListSearcher:
    method = "random"

    def __init__(self, configs: list[TrialConfig | None], fail_first: bool = False):
        self.configs = list(configs)
        self.fail_first = fail_first
        self.observed: list[TrialRecord] = []
        self.rejected: list[list[str]] = []

    def propose(self, history, budget: BudgetSnapshot):
        if self.fail_first:
            self.fail_first = False
            raise ProposalFailed("bad json")
        if not self.configs:
            return None
        c = self.configs.pop(0)
        return None if c is None else Proposal(config=c)

    def observe(self, record):
        self.observed.append(record)
        return Feedback()

    def on_rejected(self, proposal, errors):
        self.rejected.append(errors)


def _cfg(model="yolov8n-seg", epochs=10) -> TrialConfig:
    return TrialConfig(model=model, imgsz=512, epochs=epochs, lr0=0.001, augmentation_profile="light")


def test_run_search_budget_duplicates_and_selection(tmp_path: Path, space: SearchSpace) -> None:
    trainer = _CostTrainer()
    searcher = _ListSearcher(
        [_cfg(), _cfg(), _cfg("yolov8s-seg", 20), _cfg(epochs=30), _cfg("yolov8s-seg", 30)], fail_first=True
    )
    led = BudgetLedger(100, min_trial_seconds=15)
    res = run_search(
        searcher,
        trainer,
        space,
        led,
        campaign_id="c",
        method="random",
        repeat=1,
        seed_base=1000,
        out_dir=tmp_path,
    )
    # trial0 40s, duplicate rejected, trial1 40s, trial2 truncated at 20s -> budget 0 < 15 -> stop
    assert [round(c[1]) for c in trainer.calls] == [100, 60, 20]
    assert [c[2] for c in trainer.calls] == [trial_seed(1000, 1, k) for k in range(3)] == [2000, 2001, 2002]
    assert res.n_trials == 3 and res.n_rejected == 2 and res.stop_reason == "budget_exhausted"
    assert searcher.rejected and "duplicate" in searcher.rejected[0][0]
    assert res.selected_trial_id == "random-r1-t01"  # s-seg@20ep beats n-seg@30ep truncated
    assert (tmp_path / "trials.jsonl").exists() and (tmp_path / "search_result.json").exists()
    assert res.gpu_seconds_used == pytest.approx(100)


class _StopUsageSearcher(_ListSearcher):
    """Like an LLM searcher: the stop decision costs LLM calls, exposed as ``last_stop_usage``."""

    def __init__(self, configs, stop_usage: LLMUsage | None):
        super().__init__(configs)
        self.stop_usage = stop_usage
        self.last_stop_usage: LLMUsage | None = None

    def propose(self, history, budget):
        self.last_stop_usage = None  # reset at the start of every propose()
        proposal = super().propose(history, budget)
        if proposal is None:
            self.last_stop_usage = self.stop_usage
            return None
        return proposal.model_copy(update={"llm": LLMUsage(calls=2, prompt_tokens=100, wall_seconds=1.0)})


@pytest.mark.parametrize(
    "stop_usage", [LLMUsage(calls=1, prompt_tokens=50, output_tokens=7, repairs=1), None]
)
def test_run_search_charges_the_stop_decisions_llm_usage(
    tmp_path: Path, space: SearchSpace, stop_usage: LLMUsage | None
) -> None:
    searcher = _StopUsageSearcher([_cfg()], stop_usage)
    led = BudgetLedger(1000, min_trial_seconds=15)
    res = run_search(
        searcher,
        _CostTrainer(),
        space,
        led,
        campaign_id="c",
        method="llm_reflection",
        repeat=0,
        seed_base=1000,
        out_dir=tmp_path,
    )
    assert res.stop_reason == "searcher_stop" and res.n_trials == 1
    trial = LLMUsage(calls=2, prompt_tokens=100, wall_seconds=1.0)
    expected = trial + stop_usage if stop_usage is not None else trial
    assert res.llm == expected == led.llm  # the stop decision is not lost from the LLM totals
    assert TrialRecord.model_validate_json((tmp_path / "trials.jsonl").read_text()).llm == trial


def test_run_search_without_last_stop_usage_attribute(tmp_path: Path, space: SearchSpace) -> None:
    led = BudgetLedger(1000, min_trial_seconds=15)
    res = run_search(
        _ListSearcher([None]),  # baselines have no last_stop_usage
        _CostTrainer(),
        space,
        led,
        campaign_id="c",
        method="random",
        repeat=0,
        seed_base=1000,
        out_dir=tmp_path,
    )
    assert res.stop_reason == "searcher_stop" and res.n_trials == 0 and res.llm == LLMUsage()


def test_select_best_ties() -> None:
    def rec(i, m, m50, gpu):
        from cilia_agent.core.types import BudgetEntry

        return TrialRecord(
            campaign_id="c",
            method="tpe",
            repeat=0,
            trial_index=i,
            trial_id=f"t{i}",
            seed=i,
            trainer_kind="mock",
            config=_cfg(),
            result=TrainResult(
                status=TrialStatus.COMPLETED, gpu_seconds=gpu, val_mask_map50_95=m, val_mask_map50=m50
            ),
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

    assert select_best([rec(0, 0.3, 0.5, 10), rec(1, 0.3, 0.6, 20)]).trial_index == 1
    assert select_best([rec(0, 0.3, 0.5, 20), rec(1, 0.3, 0.5, 10)]).trial_index == 1
    assert select_best([]) is None
