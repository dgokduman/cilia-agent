"""Live checks against the local Ollama server with the pinned model (run with: pytest -m ollama -s).

Skipped cleanly when the server is not reachable on loopback or the model is not installed. Settings come
from configs/campaign.yaml (including ``llm.task_description`` when present) so the live check uses exactly
the campaign's client configuration and system prompt.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import yaml

from cilia_agent.agent.actions import parse_action
from cilia_agent.agent.cost_model import CostModel
from cilia_agent.agent.llm_client import OllamaClient
from cilia_agent.agent.llm_searcher import LLMSearcher
from cilia_agent.core.protocols import ProposalFailed
from cilia_agent.core.space import SearchSpace
from cilia_agent.core.types import (
    BudgetEntry,
    BudgetSnapshot,
    EpochPoint,
    Plan,
    Proposal,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)

pytestmark = pytest.mark.ollama
ROOT = Path(__file__).resolve().parents[1]
LLM = yaml.safe_load((ROOT / "configs" / "campaign.yaml").read_text())["llm"]


@pytest.fixture(scope="module")
def client() -> OllamaClient:
    try:
        # trust_env=False like OllamaClient: a proxy from the environment must not see this request either
        tags = httpx.get(f"{LLM['base_url']}/api/tags", timeout=3, trust_env=False).json()
    except (httpx.HTTPError, ValueError):
        pytest.skip(f"Ollama not reachable at {LLM['base_url']}")
    if LLM["model"] not in {m.get("name") for m in tags.get("models", [])}:
        pytest.skip(f"model {LLM['model']} not installed (ollama pull {LLM['model']})")
    return OllamaClient(
        LLM["base_url"],
        LLM["model"],
        think=LLM["think"],
        keep_alive=LLM["keep_alive"],
        num_ctx=LLM["num_ctx"],
        options=LLM["options"],
        timeout_seconds=LLM["request_timeout_seconds"],
        expected_digest_prefix=LLM["expected_digest_prefix"],
    )


@pytest.fixture(scope="module")
def space() -> SearchSpace:
    return SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")


def _searcher(space: SearchSpace, client: OllamaClient, reflection: bool) -> LLMSearcher:
    return LLMSearcher(
        space,
        client,
        reflection=reflection,
        seed=1000,
        cost_model=CostModel.from_pilot(ROOT / "results" / "pilot_costs.json"),
        max_turns=LLM["max_turns_per_decision"],
        max_repairs=LLM["max_repairs"],
        memory_max_lessons=LLM["memory_max_lessons"],
        lesson_max_chars=LLM["lesson_max_chars"],
        task_description=LLM.get("task_description"),
    )


def _synthetic(
    i: int, config: dict, val: float | None, gpu: float, status=TrialStatus.COMPLETED
) -> TrialRecord:
    c = TrialConfig(**config)
    done = c.epochs if status == TrialStatus.COMPLETED else 0
    curve = [
        EpochPoint(
            epoch=e,
            seconds=gpu * e / (c.epochs + 2),
            val_mask_map50_95=(val or 0) * min(1.0, 0.3 + 0.7 * e / c.epochs),
            val_mask_map50=min(1.0, 2.1 * (val or 0) * e / c.epochs),
            train_seg_loss=2.0 - e / 30,
            val_seg_loss=2.2 - e / 40,
        )
        for e in range(1, done + 1)
    ]
    scored = status == TrialStatus.COMPLETED
    return TrialRecord(
        campaign_id="live",
        method="llm_reflection",
        repeat=0,
        trial_index=i,
        trial_id=f"llm_reflection-r0-t{i:02d}",
        seed=1000 + i,
        trainer_kind="synthetic",
        config=c,
        plan=Plan(hypothesis="synthetic trial", expected_effect="baseline", expected_val_map=0.3),
        result=TrainResult(
            status=status,
            gpu_seconds=gpu,
            epochs_completed=done,
            val_mask_map50_95=val if scored else None,
            val_mask_map50=min(1.0, 2.1 * val) if scored else None,
            curve=curve,
        ),
        budget=BudgetEntry(
            total_gpu_seconds=1800,
            granted_gpu_seconds=1800,
            charged_gpu_seconds=gpu,
            remaining_before=1800,
            remaining_after=1800 - gpu,
            overrun_seconds=0,
        ),
        started_at="x",
        ended_at="y",
        wall_seconds=gpu,
    )


THREE_TRIALS = [
    _synthetic(
        0,
        {"model": "yolov8n-seg", "imgsz": 512, "epochs": 10, "lr0": 0.001, "augmentation_profile": "default"},
        0.21,
        95.0,
    ),
    _synthetic(
        1,
        {"model": "yolov8s-seg", "imgsz": 640, "epochs": 20, "lr0": 0.001, "augmentation_profile": "default"},
        0.29,
        340.0,
    ),
    _synthetic(
        2,
        {"model": "yolov8s-seg", "imgsz": 640, "epochs": 30, "lr0": 0.003, "augmentation_profile": "heavy"},
        None,
        41.0,
        status=TrialStatus.FAILED_OOM,
    ),
]


# keys that must be null for each action (the parser ignores them, but filling them shows sloppy protocol use)
NOT_APPLICABLE = {
    "check_config": ("trial_id", "hypothesis", "expected_effect", "expected_val_map"),
    "get_trial_curve": ("config", "hypothesis", "expected_effect", "expected_val_map"),
    "run_trial": ("trial_id",),
    "stop": ("config", "trial_id", "hypothesis", "expected_effect", "expected_val_map"),
}


def _report(searcher: LLMSearcher, space: SearchSpace, history: list[TrialRecord]) -> list[dict]:
    """Print per-call latency, tokens and protocol use; return one row per LLM call."""
    rows = []
    for t in searcher.transcript:
        action, errors, filled = None, None, None
        if t["response_content"] is not None and t["kind"] == "decision":
            action, errors = parse_action(t["response_content"], space, history)
            data = json.loads(t["response_content"]) if action else {}
            filled = [k for k in NOT_APPLICABLE.get(data.get("action"), ()) if data.get(k) is not None]
        u = t["usage"] or {}
        rows.append(
            {
                "kind": t["kind"],
                "action": action.name if action else None,
                "errors": errors,
                "filled_not_applicable": filled,
                "latency_s": round((u.get("wall_seconds") or 0) + (u.get("load_seconds") or 0), 2),
                "load_s": round(u.get("load_seconds") or 0, 2),
                "prompt_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("output_tokens"),
                "response": t["response_content"],
                "error": t["error"],
            }
        )
    print(json.dumps(rows, indent=1))
    return rows


def test_verify_model_digest(client: OllamaClient) -> None:
    info = client.verify_model()
    print(json.dumps(info, indent=1))
    assert info["digest"].startswith(LLM["expected_digest_prefix"])
    assert info["server_version"] == "0.40.21"


def test_decision_from_empty_history(client: OllamaClient, space: SearchSpace) -> None:
    s = _searcher(space, client, reflection=True)
    budget = BudgetSnapshot(total=1800, spent=0, remaining=1800, min_trial=90, n_trials=0, n_rejected=0)
    try:
        proposal = s.propose([], budget)
    finally:
        rows = _report(s, space, [])
    assert isinstance(proposal, Proposal), "the agent should start a trial with the whole budget left"
    assert space.validate(proposal.config.model_dump())[0] == proposal.config
    assert proposal.plan and proposal.plan.hypothesis and 0 <= proposal.plan.expected_val_map <= 1
    assert rows[-1]["action"] == "run_trial" and rows[-1]["errors"] == []
    assert client.loaded_models() == []  # keep_alive=0: the GPU is free again for YOLO


def test_decision_with_three_trials_and_reflection(client: OllamaClient, space: SearchSpace) -> None:
    s = _searcher(space, client, reflection=True)
    history = THREE_TRIALS
    spent = sum(r.budget.charged_gpu_seconds for r in history)
    budget = BudgetSnapshot(
        total=1800, spent=spent, remaining=1800 - spent, min_trial=90, n_trials=3, n_rejected=0
    )
    try:
        proposal = s.propose(history, budget)
    except ProposalFailed:
        _report(s, space, history)
        raise
    assert isinstance(proposal, Proposal)
    assert proposal.config.key() not in {r.config.key() for r in history}
    # pretend the proposed trial ran and scored a bit better than the best so far, then reflect on it
    outcome = _synthetic(3, proposal.config.model_dump(), 0.31, 300.0).model_copy(
        update={"plan": proposal.plan}
    )
    feedback = s.observe(outcome)
    _report(s, space, history)
    assert feedback.reflection and feedback.hypothesis_supported in ("yes", "no", "unclear")
    assert s.n_reflection_failures == 0
    print("LESSON:", feedback.reflection, "| supported:", feedback.hypothesis_supported)


@pytest.mark.parametrize(("val", "expected"), [(0.32, "yes"), (0.26, "no")])
def test_reflection_judges_direction_not_exact_prediction(
    client: OllamaClient, space: SearchSpace, val: float, expected: str
) -> None:
    """t01 scored 0.29. The plan predicts 0.40 (missed either way); only the direction may decide the label:
    +0.03 -> yes, -0.03 -> no (both far from the 0.005 noise band)."""
    s = _searcher(space, client, reflection=True)
    s._history = list(THREE_TRIALS)  # as if propose() had seen these three trials
    plan = Plan(
        hypothesis=(
            "Raising lr0 from 0.001 to 0.003 with the same s/640/20ep/default setup should raise the score "
            "compared with t01, because the pretrained model adapts faster."
        ),
        expected_effect="higher val mAP50-95 than t01",
        expected_val_map=0.40,
    )
    config = {
        "model": "yolov8s-seg",
        "imgsz": 640,
        "epochs": 20,
        "lr0": 0.003,
        "augmentation_profile": "default",
    }
    outcome = _synthetic(3, config, val, 330.0).model_copy(update={"plan": plan})
    feedback = s.observe(outcome)
    _report(s, space, list(THREE_TRIALS))
    print("LESSON:", feedback.reflection, "| supported:", feedback.hypothesis_supported)
    assert s.n_reflection_failures == 0 and feedback.reflection
    assert feedback.hypothesis_supported == expected
