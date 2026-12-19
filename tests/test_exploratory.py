"""Exploratory extension (overnight_exploratory_v1): wider space, curve diagnostics, curve nudge.

The v1 behaviour must stay unchanged when the new flags are off (the defaults)."""

from __future__ import annotations

from pathlib import Path

from test_agent import act, budget, cfg, record

from cilia_agent import campaign
from cilia_agent.agent.llm_client import FakeLLMClient
from cilia_agent.agent.llm_searcher import LLMSearcher
from cilia_agent.agent.prompts import diagnostics_section, state_message
from cilia_agent.agent.tools import curve_diagnosis, get_trial_curve
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.types import TrialConfig
from cilia_agent.trainers.mock import MockTrainer

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "exploratory"


def test_short_names_v1_unchanged_and_yolo11_kept():
    assert TrialConfig(**cfg(model="yolov8n-seg")).short().startswith("n/512/")
    assert TrialConfig(**cfg(model="yolov8m-seg")).short().startswith("m/512/")
    assert TrialConfig(**cfg(model="yolo11s-seg")).short().startswith("11s/512/")


def test_exploratory_configs_load_and_mock_covers_the_space():
    c = campaign.load_config(EXP / "campaign.yaml")
    assert c.campaign_id != campaign.load_config().campaign_id  # never the pre-registered campaign
    assert c.llm.diagnostics_in_state and c.llm.require_curve_before_run
    assert not campaign.load_config().llm.diagnostics_in_state  # v1 defaults stay off
    space = SearchSpace.from_yaml(EXP / "search_space.yaml")
    assert space.version() != SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml").version()
    mock = MockTrainer()
    for model in space.dimensions["model"]:
        for imgsz in space.dimensions["imgsz"]:
            assert (model, imgsz) in mock.seconds_per_epoch
        score = mock.expected_score(TrialConfig(**cfg(model=model, epochs=100, lr0=0.01, aug="default")))
        assert -1 < score < 1


def test_pilot_costs_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CILIA_PILOT_COSTS", "results/x.json")
    assert campaign._path_from_env("CILIA_PILOT_COSTS", tmp_path) == campaign.ROOT / "results" / "x.json"
    monkeypatch.setenv("CILIA_PILOT_COSTS", str(tmp_path / "abs.json"))
    assert campaign._path_from_env("CILIA_PILOT_COSTS", Path("d")) == tmp_path / "abs.json"
    monkeypatch.delenv("CILIA_PILOT_COSTS")
    assert campaign._path_from_env("CILIA_PILOT_COSTS", Path("d")) == Path("d")


def test_curve_diagnosis_numbers():
    r = record(0, cfg(epochs=10))  # curve rises 0.01 per epoch
    d = curve_diagnosis(r)
    assert d["trial_id"] == "t00" and d["epochs_requested"] == 10 and d["best_epoch"] == 10
    assert d["still_improving"] is True and abs(d["last_third_gain"] - 0.03) < 1e-6
    assert d["val_loss_rise"] == 0.0
    text = diagnostics_section([r, record(1, cfg(epochs=20), val=0.2)])
    assert text.startswith("DIAGNOSTICS") and "t00 (best so far" in text and "t01 (latest" in text
    assert "/secret" not in text and diagnostics_section([]) is None


def test_extended_curve_only_when_asked():
    r = record(0)
    plain = get_trial_curve("t00", [r])
    assert set(plain) == {"trial_id", "points"} and "val_mask_precision" not in plain["points"][0]
    ext = get_trial_curve("t00", [r], extended=True)
    assert ext["diagnosis"]["best_epoch"] == 10 and "val_mask_recall" in ext["points"][0]


def test_state_message_unchanged_without_diagnostics():
    h = [record(0)]
    assert state_message(h, budget(), lessons=None, rejection_errors=[], turns_left=5) == state_message(
        h, budget(), lessons=None, rejection_errors=[], turns_left=5, diagnostics=None
    )


def _searcher(script, **kw):
    space = SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")
    return LLMSearcher(space, FakeLLMClient(script), reflection=False, seed=1, **kw)


def test_curve_nudge_once_then_accepts():
    new = cfg(imgsz=640)
    s = _searcher(
        [act("run_trial", new), act("get_trial_curve", trial_id="t00"), act("run_trial", new)],
        require_curve_before_run=True,
        diagnostics_in_state=True,
    )
    p = s.propose([record(0)], budget(n_trials=1))
    assert p is not None and p.config.imgsz == 640 and p.attempts == 1 and s.n_curve_nudges == 1
    calls = s.client.calls
    assert "DIAGNOSTICS" in calls[0][1]["content"]
    assert calls[1][-1]["content"].startswith("Before this run_trial") and '"t00"' in calls[1][-1]["content"]
    # an agent that ignores the nudge is accepted on its second run_trial (no repair, no failure)
    s2 = _searcher([act("run_trial", new), act("run_trial", new)], require_curve_before_run=True)
    assert s2.propose([record(0)], budget(n_trials=1)) is not None and s2.n_curve_nudges == 1


def test_no_nudge_by_default_or_without_history():
    new = cfg(imgsz=640)
    s = _searcher([act("run_trial", new)])
    assert s.propose([record(0)], budget(n_trials=1)) is not None and s.n_curve_nudges == 0
    assert "DIAGNOSTICS" not in s.client.calls[0][1]["content"]
    first = _searcher([act("run_trial", new)], require_curve_before_run=True)
    assert first.propose([], budget()) is not None and first.n_curve_nudges == 0
