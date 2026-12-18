"""Privacy: nothing path-like, image-derived or identifying may ever reach the LLM.

A full core.runner.run_search with a stub trainer whose results carry a "patient" weights path, a "patient"
error string and a data path in applied_args. Every message the fake LLM receives is checked, for both
variants, while the agent exercises every tool and the reflection step.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from cilia_agent.agent.llm_client import FakeLLMClient
from cilia_agent.agent.llm_searcher import LLMSearcher
from cilia_agent.core.budget import BudgetLedger
from cilia_agent.core.runner import run_search
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.types import EpochPoint, TrainResult, TrialStatus

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("secret", "patient", "/data", ".pt", "weights", "applied_args", "FileNotFoundError", "-r0-")
ABSOLUTE_PATH = re.compile(r"(?<![\w./])/[A-Za-z_]|[A-Za-z]:\\|~/")


class LeakyStubTrainer:
    """Every result carries identifying strings that must never be shown to the LLM."""

    kind = "stub"

    def __init__(self) -> None:
        self.n = 0

    def run_trial(self, config, max_gpu_seconds, seed, *, trial_dir, overrides=None):
        self.n += 1
        common = {
            "gpu_seconds": min(60.0, max_gpu_seconds),
            "applied_args": {"data": "/data/patient_007/data.yaml", "project": str(trial_dir)},
            "weights_path": "/secret/patient_007/best.pt",
            "weights_sha256": "ab" * 32,
        }
        if self.n == 2:
            return TrainResult(
                status=TrialStatus.FAILED_ERROR,
                epochs_completed=0,
                error="exception:FileNotFoundError /data/patient_007",
                **common,
            )
        curve = [
            EpochPoint(
                epoch=e,
                seconds=5.0 * e,
                val_mask_map50_95=0.02 * e,
                val_mask_map50=0.04 * e,
                train_seg_loss=1.5 - 0.05 * e,
                val_seg_loss=1.8 - 0.05 * e,
            )
            for e in range(1, config.epochs + 1)
        ]
        return TrainResult(
            status=TrialStatus.COMPLETED,
            epochs_completed=config.epochs,
            val_mask_map50_95=0.2 + 0.01 * self.n,
            val_mask_map50=0.5,
            curve=curve,
            error=None,
            **common,
        )


class ScriptedBrain:
    """Plays the LLM: curve lookup when there is history, then check_config, then run_trial; reflects."""

    def __init__(self, space: SearchSpace) -> None:
        self.configs = iter(space.all_configs())
        self.pending: dict | None = None

    @staticmethod
    def _act(action: str, config=None, trial_id=None) -> str:
        run = action == "run_trial"
        return json.dumps(
            {
                "reasoning": "r",
                "action": action,
                "config": config,
                "trial_id": trial_id,
                "hypothesis": "h" if run else None,
                "expected_effect": "e" if run else None,
                "expected_val_map": 0.3 if run else None,
            }
        )

    def __call__(self, messages: list[dict[str, str]]) -> str:
        last = messages[-1]["content"]
        if last.startswith("REFLECTION"):
            return json.dumps(
                {"lesson": "the failed trial cost time without a score", "hypothesis_supported": "unclear"}
            )
        if last.startswith("TOOL_RESULT check_config"):
            return self._act("run_trial", self.pending)
        shown = re.findall(r"^(t\d\d) \|", last, flags=re.MULTILINE)
        if shown and last.startswith("DECISION"):
            return self._act("get_trial_curve", trial_id=shown[-1])  # latest trial (t01 is the failed one)
        self.pending = next(self.configs).model_dump()
        return self._act("check_config", self.pending)


@pytest.mark.parametrize("reflection", [True, False])
def test_nothing_identifying_reaches_the_llm(tmp_path: Path, reflection: bool) -> None:
    space = SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")
    brain = ScriptedBrain(space)
    fake = FakeLLMClient([brain] * 200)
    searcher = LLMSearcher(space, fake, reflection=reflection, seed=1000)
    method = searcher.method
    res = run_search(
        searcher,
        LeakyStubTrainer(),
        space,
        BudgetLedger(300, min_trial_seconds=30),
        campaign_id="privacy",
        method=method,
        repeat=0,
        seed_base=1000,
        out_dir=tmp_path / method / "r0",
    )
    assert res.n_trials == 5 and res.n_failed == 1 and res.stop_reason == "budget_exhausted"

    sent = [m["content"] for call in fake.calls for m in call]
    kinds = {c[-1]["content"].split(" ", 1)[0] for c in fake.calls}
    assert {"TOOL_RESULT"} <= kinds and ("REFLECTION" in kinds) == reflection  # all paths were exercised
    assert any("TOOL_RESULT get_trial_curve" in s for s in sent)
    assert any(
        "COST ESTIMATES" in s and "measured in this search" in s for s in sent
    )  # cost table checked too
    assert any('"soft_stop_reserve_seconds"' in s for s in sent)
    for text in sent:
        low = text.lower()
        for bad in FORBIDDEN:
            assert bad.lower() not in low, f"{bad!r} leaked into an LLM message"
        assert not ABSOLUTE_PATH.search(text), f"absolute path in LLM message: {ABSOLUTE_PATH.search(text)}"
        assert str(tmp_path) not in text
    # the stub really did produce the leaky fields (otherwise the test proves nothing)
    trials = [json.loads(x) for x in (tmp_path / method / "r0" / "trials.jsonl").read_text().splitlines()]
    assert all("patient_007" in t["result"]["weights_path"] for t in trials)
    assert any((t["result"]["error"] or "").startswith("exception:FileNotFoundError") for t in trials)
    if reflection:
        assert all(t["reflection"] for t in trials) and len(searcher.memory) == 5
    else:
        assert all(t["reflection"] is None for t in trials)

    searcher.dump_transcript(tmp_path / "llm_transcript.jsonl")
    transcript = (tmp_path / "llm_transcript.jsonl").read_text()
    assert "patient" not in transcript and "secret" not in transcript
