"""Unit tests for the LLM agent (FakeLLMClient only; no server, no real trainer)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from cilia_agent.agent import llm_client
from cilia_agent.agent.actions import action_schema, parse_action, reflection_schema
from cilia_agent.agent.cost_model import (
    DEFAULT_OVERHEAD_SECONDS,
    DEFAULT_SECONDS_PER_EPOCH,
    DEFAULT_VALIDATION_SECONDS,
    CostModel,
)
from cilia_agent.agent.llm_client import FakeLLMClient, LLMError, OllamaClient
from cilia_agent.agent.llm_searcher import LLMSearcher
from cilia_agent.agent.memory import LessonMemory
from cilia_agent.agent.prompts import (
    AUGMENTATION_TEXT,
    DEFAULT_TASK_DESCRIPTION,
    HISTORY_HEADER,
    REFLECTION_NOTE,
    clean_task_description,
    cost_section,
    lessons_section,
    reflection_message,
    state_message,
    system_prompt,
)
from cilia_agent.agent.tools import check_config, cost_overview, get_trial_curve
from cilia_agent.core.protocols import ProposalFailed
from cilia_agent.core.space import DIM_ORDER, SearchSpace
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

ROOT = Path(__file__).resolve().parents[1]


# --- helpers ------------------------------------------------------------------------------------------------
@pytest.fixture
def space() -> SearchSpace:
    return SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml")


def cfg(model="yolov8n-seg", imgsz=512, epochs=10, lr0=0.001, aug="light") -> dict[str, Any]:
    return {"model": model, "imgsz": imgsz, "epochs": epochs, "lr0": lr0, "augmentation_profile": aug}


def act(action: str, config: dict | None = None, trial_id: str | None = None, *, plan: bool = True) -> dict:
    run = action == "run_trial" and plan
    return {
        "reasoning": "short reason",
        "action": action,
        "config": config,
        "trial_id": trial_id,
        "hypothesis": "larger images resolve thin cilia better" if run else None,
        "expected_effect": "higher val mAP than t00" if run else None,
        "expected_val_map": 0.3 if run else None,
    }


def budget(remaining: float = 1500.0, total: float = 1800.0, n_trials: int = 0) -> BudgetSnapshot:
    return BudgetSnapshot(
        total=total,
        spent=total - remaining,
        remaining=remaining,
        min_trial=90,
        n_trials=n_trials,
        n_rejected=0,
    )


def record(
    i: int,
    config: dict | None = None,
    *,
    status: TrialStatus = TrialStatus.COMPLETED,
    val: float | None = 0.3,
    gpu: float = 100.0,
    epochs_done: int | None = None,
    n_points: int | None = None,
    supported: str | None = None,
) -> TrialRecord:
    c = TrialConfig(**(config or cfg()))
    done = c.epochs if epochs_done is None else epochs_done
    n_points = done if n_points is None else n_points
    curve = [
        EpochPoint(
            epoch=e + 1,
            seconds=(e + 1) * 7.123456,
            val_mask_map50_95=0.01 * (e + 1) + 0.000012345,
            val_mask_map50=0.02 * (e + 1),
            train_seg_loss=2.0 - 0.01 * e,
            val_seg_loss=2.5 - 0.01 * e,
        )
        for e in range(n_points)
    ]
    scored = status in (TrialStatus.COMPLETED, TrialStatus.TRUNCATED)
    return TrialRecord(
        campaign_id="c",
        method="llm_reflection",
        repeat=0,
        trial_index=i,
        trial_id=f"llm_reflection-r0-t{i:02d}",
        seed=1000 + i,
        trainer_kind="stub",
        config=c,
        plan=Plan(hypothesis="h", expected_effect="e", expected_val_map=0.25),
        result=TrainResult(
            status=status,
            gpu_seconds=gpu,
            epochs_completed=done,
            val_mask_map50_95=val if scored else None,
            val_mask_map50=(val + 0.3) if scored and val is not None else None,
            curve=curve,
            weights_path="/secret/best.pt",
            error=None if scored else "exception:Boom",
        ),
        budget=BudgetEntry(
            total_gpu_seconds=1800,
            granted_gpu_seconds=1800,
            charged_gpu_seconds=gpu,
            remaining_before=1800,
            remaining_after=1800 - gpu,
            overrun_seconds=0,
        ),
        hypothesis_supported=supported,
        started_at="x",
        ended_at="y",
        wall_seconds=1.0,
    )


def searcher(space, script, *, reflection=False, **kw) -> tuple[LLMSearcher, FakeLLMClient]:
    fake = FakeLLMClient(script)
    return LLMSearcher(space, fake, reflection=reflection, seed=1000, **kw), fake


# --- schema -------------------------------------------------------------------------------------------------
def test_action_schema_is_built_from_the_space(space: SearchSpace) -> None:
    schema = action_schema(space)
    assert schema["required"] == list(schema["properties"]) and schema["additionalProperties"] is False
    assert schema["properties"]["action"]["enum"] == ["check_config", "get_trial_curve", "run_trial", "stop"]
    config_alt, null_alt = schema["properties"]["config"]["anyOf"]
    assert null_alt == {"type": "null"}
    props = config_alt["properties"]
    assert list(props) == list(DIM_ORDER) and config_alt["required"] == list(DIM_ORDER)
    assert props["model"] == {"type": "string", "enum": ["yolov8n-seg", "yolov8s-seg"]}
    assert props["imgsz"] == {"type": "integer", "enum": [512, 640]}
    assert props["epochs"]["enum"] == [10, 20, 30]
    assert props["lr0"] == {"type": "number", "enum": [0.0003, 0.001, 0.003]}
    for key in ("trial_id", "hypothesis", "expected_effect", "expected_val_map"):
        assert {"type": "null"} in schema["properties"][key]["anyOf"]
    small = SearchSpace({**space.dimensions, "imgsz": (320,)})
    assert action_schema(small)["properties"]["config"]["anyOf"][0]["properties"]["imgsz"]["enum"] == [320]
    refl = reflection_schema(123)
    assert refl["properties"]["lesson"]["maxLength"] == 123
    assert refl["properties"]["hypothesis_supported"]["enum"] == ["yes", "no", "unclear"]
    json.dumps(schema)  # must be JSON-serialisable for the request body


def test_parse_action_rules(space: SearchSpace) -> None:
    hist = [record(0)]
    a, errs = parse_action(json.dumps(act("run_trial", cfg(imgsz=640))), space, hist)
    assert errs == [] and a.config.imgsz == 640 and a.plan.expected_val_map == 0.3
    _, errs = parse_action(json.dumps(act("run_trial", cfg(imgsz=640), plan=False)), space, hist)
    assert any("hypothesis" in e for e in errs) and any("expected_val_map" in e for e in errs)
    bad = act("run_trial", cfg(imgsz=640)) | {"expected_val_map": 1.5}
    assert any("between 0 and 1" in e for e in parse_action(json.dumps(bad), space, hist)[1])
    assert "unknown" in parse_action(json.dumps(act("train")), space, hist)[1][0]
    assert "not valid JSON" in parse_action("{oops", space, hist)[1][0]
    assert "needs 'config'" in parse_action(json.dumps(act("check_config")), space, hist)[1][0]
    a, errs = parse_action(json.dumps(act("check_config", cfg(imgsz=999))), space, hist)
    assert errs == [] and a.raw_config["imgsz"] == 999  # validity is the tool's job
    assert parse_action(json.dumps(act("get_trial_curve", trial_id="t00")), space, hist)[0].trial_id == "t00"
    errs = parse_action(json.dumps(act("get_trial_curve", trial_id="llm_reflection-r0-t00")), space, hist)[1]
    assert "existing trial ids: ['t00']" in errs[0]
    assert parse_action(json.dumps(act("stop")), space, [])[0].name == "stop"


# --- decision loop ------------------------------------------------------------------------------------------
def test_happy_path_check_then_run(space: SearchSpace) -> None:
    s, fake = searcher(space, [act("check_config", cfg()), act("run_trial", cfg())])
    p = s.propose([], budget())
    assert (
        isinstance(p, Proposal) and p.config == TrialConfig(**cfg()) and p.attempts == 1 and p.rejected == []
    )
    assert p.plan.hypothesis.startswith("larger") and p.plan.expected_val_map == 0.3
    assert p.llm.calls == 2 and p.llm.repairs == 0
    tool_msg = fake.calls[1][-1]["content"]
    assert tool_msg.startswith("TOOL_RESULT check_config: ")
    result = json.loads(tool_msg.split(": ", 1)[1].split("\n")[0])
    assert result["valid"] is True and result["duplicate_of"] is None
    assert result["estimated_gpu_seconds"] == pytest.approx(DEFAULT_OVERHEAD_SECONDS + 10 * 7.0)
    assert result["fits_remaining_budget"] is True
    assert fake.calls[1][-2]["role"] == "assistant"  # the model's own reply is kept in the conversation
    assert len(set(fake.seeds)) == 2 and all(isinstance(x, int) for x in fake.seeds)
    assert [t["kind"] for t in s.transcript] == ["decision", "decision"]
    assert fake.schemas[0] == action_schema(space)


def test_repair_path(space: SearchSpace) -> None:
    script = ["this is not json", act("run_trial", cfg(imgsz=700)), act("run_trial", cfg(imgsz=640))]
    s, fake = searcher(space, script)
    p = s.propose([], budget())
    assert p.config.imgsz == 640 and p.attempts == 3 and len(p.rejected) == 2
    assert p.llm.calls == 3 and p.llm.repairs == 2 and p.llm.invalid_actions == 1
    assert p.rejected[0]["raw"] == {"content": "this is not json"}
    assert p.rejected[1]["raw"]["config"]["imgsz"] == 700
    second_repair = fake.calls[2][-1]["content"]
    assert (
        second_repair.startswith("ERROR")
        and "imgsz=700 not allowed; choose one of [512, 640]" in second_repair
    )
    assert "not valid JSON" in fake.calls[1][-1]["content"]


def test_too_many_repairs_raises_proposal_failed(space: SearchSpace) -> None:
    s, _ = searcher(space, ["{", "{", "{", act("run_trial", cfg())], max_repairs=2)
    with pytest.raises(ProposalFailed) as exc:
        s.propose([], budget())
    assert exc.value.reason == "max_repairs" and len(exc.value.rejected) == 3
    assert exc.value.llm.calls == 3 and exc.value.llm.repairs == 2


def test_duplicate_is_repaired(space: SearchSpace) -> None:
    hist = [record(0, cfg())]
    s, fake = searcher(space, [act("run_trial", cfg()), act("run_trial", cfg(epochs=20))])
    p = s.propose(hist, budget(n_trials=1))
    assert p.config.epochs == 20 and p.attempts == 2
    assert "already trained as t00" in fake.calls[1][-1]["content"]


def test_get_trial_curve_tool(space: SearchSpace) -> None:
    hist = [record(0, cfg(epochs=30), n_points=35)]
    s, fake = searcher(space, [act("get_trial_curve", trial_id="t00"), act("run_trial", cfg(epochs=20))])
    s.propose(hist, budget(n_trials=1))
    msg = fake.calls[1][-1]["content"]
    assert msg.startswith("TOOL_RESULT get_trial_curve: ")
    result = json.loads(msg.split(": ", 1)[1].split("\n")[0])
    assert result["trial_id"] == "t00" and len(result["points"]) == 30 and result["points"][-1]["epoch"] == 35
    assert result["points"][0]["val_mask_map50_95"] == round(0.01 + 0.000012345, 4)
    assert set(result["points"][0]) == {
        "epoch",
        "seconds",
        "val_mask_map50_95",
        "val_mask_map50",
        "train_seg_loss",
        "val_seg_loss",
    }
    assert "secret" not in msg and "error" not in msg
    assert get_trial_curve("t00", [record(0, n_points=5)])["points"][-1]["epoch"] == 5


def test_stop_returns_none_and_turn_limit(space: SearchSpace) -> None:
    s, _ = searcher(space, [act("stop")])
    assert s.last_stop_usage is None
    assert s.propose([], budget()) is None
    assert s.last_stop_usage is not None and s.last_stop_usage.calls == 1
    # the stop decision's usage covers every call of that decision (here a repair, a tool call and the stop)
    s, _ = searcher(space, ["{", act("check_config", cfg()), act("stop"), act("run_trial", cfg())])
    assert s.propose([], budget()) is None
    usage = s.last_stop_usage
    assert usage.calls == 3 and usage.repairs == 1 and usage.prompt_tokens > 0
    assert isinstance(s.propose([], budget()), Proposal) and s.last_stop_usage is None  # reset per propose
    s, fake = searcher(space, [act("check_config", cfg())] * 3, max_turns=3)
    with pytest.raises(ProposalFailed) as exc:
        s.propose([], budget())
    assert exc.value.reason == "max_turns" and len(fake.calls) == 3
    assert "last turn" in fake.calls[2][-1]["content"]


def test_llm_error_becomes_proposal_failed(space: SearchSpace) -> None:
    s, _ = searcher(space, [act("check_config", cfg()), LLMError("server down")])
    with pytest.raises(ProposalFailed) as exc:
        s.propose([], budget())
    assert exc.value.reason.startswith("llm_error") and exc.value.llm.calls == 1
    assert s.transcript[-1]["error"] == "server down"


def test_runner_rejection_is_shown_next_time(space: SearchSpace) -> None:
    s, fake = searcher(space, [act("run_trial", cfg()), act("run_trial", cfg(epochs=20))])
    p = s.propose([], budget())
    s.on_rejected(p, ["duplicate configuration n/512/10ep/lr0.001/light was already trained in this search"])
    s.propose([], budget())
    assert (
        "rejected by the runner" in fake.calls[1][1]["content"]
        and "duplicate configuration" in fake.calls[1][1]["content"]
    )
    assert "rejected by the runner" not in fake.calls[0][1]["content"]


# --- reflection ---------------------------------------------------------------------------------------------
def test_reflection_adds_lesson_and_no_reflection_makes_no_call(space: SearchSpace, tmp_path: Path) -> None:
    lesson = {
        "lesson": "n-seg at 512 px plateaus after 10 epochs;\ntry 640 px next.",
        "hypothesis_supported": "no",
    }
    s, fake = searcher(
        space, [act("run_trial", cfg()), lesson, act("run_trial", cfg(imgsz=640))], reflection=True
    )
    s.propose([], budget())
    fb = s.observe(record(0, cfg()))
    assert fb.reflection == "n-seg at 512 px plateaus after 10 epochs; try 640 px next."
    assert fb.hypothesis_supported == "no" and fb.llm.calls == 1 and len(s.memory) == 1
    refl_msg = fake.calls[1][-1]["content"]
    assert refl_msg.startswith("REFLECTION on trial t00") and "hypothesis: h" in refl_msg
    assert fake.schemas[1] == reflection_schema(280)
    s.propose([record(0, cfg(), supported="no")], budget(n_trials=1))
    assert "after t00: n-seg at 512 px plateaus" in fake.calls[2][1]["content"]
    s.dump_transcript(tmp_path / "llm_transcript.jsonl")
    lines = [json.loads(x) for x in (tmp_path / "llm_transcript.jsonl").read_text().splitlines()]
    assert [x["kind"] for x in lines] == ["decision", "reflection", "decision"]
    assert {"kind", "trial_index", "messages_sent_count", "response_content", "usage"} <= set(lines[0])

    s2, fake2 = searcher(space, [act("run_trial", cfg())], reflection=False)
    s2.propose([], budget())
    fb2 = s2.observe(record(0, cfg()))
    assert fb2.reflection is None and fb2.llm.calls == 0 and len(fake2.calls) == 1 and s2.memory is None


def test_reflection_failure_never_crashes(space: SearchSpace) -> None:
    good = {"lesson": "a rule", "hypothesis_supported": "unclear"}
    script = [
        "not json",
        LLMError("boom"),
        {"lesson": "", "hypothesis_supported": "maybe"},
        RuntimeError("?"),
    ]
    s, _ = searcher(space, [*script, good], reflection=True)
    assert s.n_reflection_failures == 0
    fb = s.observe(record(0))
    assert fb.reflection is None and fb.llm.calls == 1 and fb.llm.invalid_actions == 1
    fb = s.observe(record(1, cfg(epochs=20)))
    assert fb.reflection is None and fb.llm.calls == 0
    fb = s.observe(record(2, cfg(epochs=30)))  # valid JSON, unusable content
    assert fb.reflection is None and fb.hypothesis_supported is None and fb.llm.invalid_actions == 1
    fb = s.observe(record(3, cfg(lr0=0.003)))  # a non-LLMError from the client: still no crash
    assert fb.reflection is None and fb.llm.calls == 0
    assert s.n_reflection_failures == 4 and len(s.memory) == 0
    entries = s.transcript
    assert [e["kind"] for e in entries] == ["reflection"] * 4
    assert entries[0]["error"].startswith("invalid reflection reply: reply is not valid JSON")
    assert entries[0]["response_content"] == "not json"
    assert entries[1]["error"] == "boom" and entries[1]["response_content"] is None
    assert "'lesson' must be a non-empty string" in entries[2]["error"]
    assert "'hypothesis_supported' must be one of" in entries[2]["error"]
    assert entries[3]["error"] == "unexpected RuntimeError"
    fb = s.observe(record(4, cfg(lr0=0.0003)))  # the next good reply is used normally
    assert fb.reflection == "a rule" and s.n_reflection_failures == 4 and s.transcript[-1]["error"] is None
    fb = s.observe(record(5, cfg(imgsz=640)))  # script exhausted -> LLMError -> empty feedback
    assert fb.reflection is None and s.n_reflection_failures == 5 and len(s.memory) == 1


def test_reflection_prompt_defines_support_by_direction(space: SearchSpace) -> None:
    hist = [
        record(0, cfg(), val=0.30),
        record(1, cfg(epochs=20), status=TrialStatus.FAILED_OOM, epochs_done=0),
        record(2, cfg(imgsz=640), val=0.32),
    ]
    plan = Plan(
        hypothesis="640 px should raise the score compared with T00 because thin objects need resolution",
        expected_effect="higher than t00 and t01; t07 does not exist",
        expected_val_map=0.4,
    )
    current = hist[2].model_copy(update={"plan": plan})
    msg = reflection_message(current, [*hist[:2], current], lessons="(no lessons yet)", lesson_max_chars=280)
    assert msg.startswith("REFLECTION on trial t02 (n/640/10ep/lr0.001/light)")
    assert "- t00 (n/512/10ep/lr0.001/light): completed, val mAP50-95 0.3000; difference +0.0200" in msg
    assert "- t01 (n/512/20ep/lr0.001/light): failed_oom, val mAP50-95 -; difference none" in msg
    assert "t07" not in msg.split("Comparison", 1)[1].split("Budget", 1)[0]  # unknown ids are ignored
    assert "DIRECTION" in msg and "more than 0.005" in msg and "at most 0.005" in msg
    assert "expected_val_map was reached does not matter" in msg
    assert "at least two trials" in msg and "do not contradict" in msg and "at most 280 characters" in msg
    assert "supported" not in msg.split("HISTORY", 1)[1].split("LESSONS", 1)[0].lower()  # no label column
    no_ref = hist[0].model_copy(update={"plan": Plan(hypothesis="baseline", expected_effect="a first score")})
    assert "the plan names no earlier trial" in reflection_message(
        no_ref, [no_ref], lessons="(no lessons yet)", lesson_max_chars=280
    )


def test_task_description_replaces_the_dataset_sentence(space: SearchSpace) -> None:
    default = system_prompt(space, reflection=False, max_turns=6)
    assert DEFAULT_TASK_DESCRIPTION in default and "thin cilia structures" in default
    nuclei = "You choose training runs for a YOLOv8 segmentation model on a public dataset of cell nuclei"
    s, fake = searcher(space, [act("stop")], task_description=nuclei)
    s.propose([], budget())
    system = fake.calls[0][0]["content"]
    assert system.startswith(f"You are an experiment-planning agent. {nuclei}. Your goal is to maximise")
    assert "cilia" not in system and system == system_prompt(
        space, reflection=False, max_turns=6, task_description=nuclei
    )
    # the rest of the system prompt is unchanged by the task description
    assert default.split("Your goal", 1)[1] == system.split("Your goal", 1)[1]
    assert LLMSearcher(space, FakeLLMClient([]), reflection=True, seed=0)._system.startswith(
        "You are an experiment-planning agent. " + DEFAULT_TASK_DESCRIPTION
    )
    assert clean_task_description("  two\n lines  ") == "two lines."
    for bad in ["", "   ", "nuclei in /Users/me/data", "see C:\\data", "~/datasets", "frames from data.yaml"]:
        with pytest.raises(ValueError):
            clean_task_description(bad)
    with pytest.raises(ValueError):
        LLMSearcher(space, FakeLLMClient([]), reflection=False, seed=0, task_description="x" * 601)


# --- ablation hygiene ---------------------------------------------------------------------------------------
def test_prompts_identical_between_variants_except_memory(space: SearchSpace) -> None:
    sys_on = system_prompt(space, reflection=True, max_turns=6)
    sys_off = system_prompt(space, reflection=False, max_turns=6)
    assert sys_on == sys_off + "\n\n" + REFLECTION_NOTE
    assert "reflect" not in sys_off.lower() and "lesson" not in sys_off.lower()

    hist = [record(0, cfg()), record(1, cfg(epochs=20), status=TrialStatus.FAILED_OOM, epochs_done=0)]
    script = [act("check_config", cfg(epochs=30)), "{bad", act("run_trial", cfg(epochs=30))]
    on, fake_on = searcher(space, list(script), reflection=True)
    off, fake_off = searcher(space, list(script), reflection=False)
    on.memory.add("t00", "a lesson")
    on.propose(hist, budget(n_trials=2))
    off.propose(hist, budget(n_trials=2))
    assert len(fake_on.calls) == len(fake_off.calls) == 3
    section = lessons_section(on.memory.render()) + "\n\n"
    for msgs_on, msgs_off in zip(fake_on.calls, fake_off.calls, strict=True):
        assert msgs_on[0]["content"] == sys_on and msgs_off[0]["content"] == sys_off
        assert msgs_on[1]["content"].count(section) == 1
        assert msgs_on[1]["content"].replace(section, "") == msgs_off[1]["content"]
        assert [m["content"] for m in msgs_on[2:]] == [m["content"] for m in msgs_off[2:]]
    assert "LESSONS" not in fake_off.calls[0][1]["content"]
    assert fake_on.seeds == fake_off.seeds


def test_cost_section_marks_runs_that_do_not_fit(space: SearchSpace) -> None:
    cm = CostModel.from_pilot(None)
    reserve, rows = cost_overview(space, [], budget(remaining=200.0), cm)
    assert reserve == pytest.approx(10.0 + 1.5 * DEFAULT_VALIDATION_SECONDS)  # the worker's rule
    assert [(r.model, r.imgsz) for r in rows] == [
        ("yolov8n-seg", 512),
        ("yolov8n-seg", 640),
        ("yolov8s-seg", 512),
        ("yolov8s-seg", 640),
    ]
    n512 = rows[0]
    assert n512.basis == "defaults" and [e for e, _, _ in n512.estimates] == [10, 20, 30]
    # 20 + 20 * 7 = 160 -> fits (160 + 17.5 <= 200); 20 + 30 * 7 = 230 -> does not
    assert [(est, fits) for _, est, fits in n512.estimates] == [(90.0, True), (160.0, True), (230.0, False)]
    text = cost_section(reserve, rows, 200.0)
    assert "yolov8n-seg | 512 | 7.0 | 90 | 160 | 230 (too long) | rough default" in text
    assert "estimate + 17.5 s end-of-run reserve <= 200.0 s remaining" in text
    # the table and check_config always agree
    for r in rows:
        for epochs, est, fits in r.estimates:
            c = cfg(model=r.model, imgsz=r.imgsz, epochs=epochs)
            res = check_config(c, space, [], budget(remaining=200.0), cm)
            assert (res["estimated_gpu_seconds"], res["fits_remaining_budget"]) == (est, fits)


def test_state_message_is_deterministic_and_complete(space: SearchSpace) -> None:
    hist = [
        record(0, cfg(), supported="yes"),
        record(1, cfg(epochs=20), status=TrialStatus.TRUNCATED, epochs_done=7),
    ]
    costs = cost_overview(space, hist, budget(n_trials=2), CostModel.from_pilot(None))
    a = state_message(hist, budget(n_trials=2), lessons=None, rejection_errors=[], turns_left=6, costs=costs)
    b = state_message(hist, budget(n_trials=2), lessons=None, rejection_errors=[], turns_left=6, costs=costs)
    assert a == b
    row = "t00 | yolov8n-seg | 512 | 10 | 0.001 | light | completed | 10/10 | 100.0 | 0.3000 | 0.6000 | 0.250"
    assert row + "\n" in a  # the reflection's "yes" is NOT shown: it would be a reflection-only channel
    assert HISTORY_HEADER in a and "supported" not in a.lower()
    assert "truncated | 7/20" in a and "remaining 1500.0 s" in a and "less than 90 s remain" in a
    assert (
        "You have 6 turns left" in a and "Best so far: t00" in a and "DECISION for the next trial (t02)" in a
    )
    assert "llm_reflection" not in a  # runner trial ids (with the method name) are never shown
    # cost estimates: one row per model x imgsz, before HISTORY; t00/t01 measured n@512 at 7.123456 s/epoch
    assert a.index("COST ESTIMATES") < a.index("HISTORY")
    assert (
        "end-of-run reserve" in a
        and "yolov8n-seg | 512 | 7.1 | 91 | 162 | 234 | measured in this search" in a
    )
    assert "yolov8s-seg | 640 | " in a and "prior scaled to this search" in a
    without = state_message(hist, budget(n_trials=2), lessons=None, rejection_errors=[], turns_left=6)
    assert "COST ESTIMATES" not in without


def test_augmentation_text_matches_profiles_yaml() -> None:
    prof = yaml.safe_load((ROOT / "configs" / "augmentation_profiles.yaml").read_text())
    light, default, heavy = AUGMENTATION_TEXT.split("\n")[1:4]
    assert (
        prof["light"]["mosaic"] == 0.0 and "no mosaic" in light and f"scale {prof['light']['scale']}" in light
    )
    assert (
        prof["default"]["mosaic"] == 1.0
        and "mosaic" in default
        and f"scale {prof['default']['scale']}" in default
    )
    assert f"rotation up to {prof['heavy']['degrees']:g} degrees" in heavy and prof["heavy"]["flipud"] > 0
    assert f"mixup {prof['heavy']['mixup']}" in heavy and f"copy-paste {prof['heavy']['copy_paste']}" in heavy
    fixed = yaml.safe_load((ROOT / "configs" / "fixed_train_args.yaml").read_text())
    assert fixed["optimizer"] == "AdamW" and f"batch size {fixed['batch']}" in system_prompt(
        SearchSpace.from_yaml(ROOT / "configs" / "search_space.yaml"), reflection=False, max_turns=6
    )


# --- memory, cost model, tools ----------------------------------------------------------------------------
def test_memory_truncation_and_recency() -> None:
    mem = LessonMemory(max_lessons=3, max_chars=20)
    stored = mem.add("t00", "line one\nline two is long enough to be cut")
    assert len(stored) <= 20 and "\n" not in stored and stored.endswith("...")
    for i in range(1, 5):
        mem.add(f"t{i:02d}", f"lesson {i}")
    assert [t for t, _ in mem.lessons] == ["t02", "t03", "t04"]
    assert mem.render().splitlines()[0] == "- after t02: lesson 2"
    assert LessonMemory().render() == "(no lessons yet)"


def test_cost_model_prior_pilot_and_online(tmp_path: Path) -> None:
    c = TrialConfig(**cfg(model="yolov8s-seg", imgsz=640, epochs=20))
    default = CostModel.from_pilot(None)
    assert default.source == "defaults"
    assert default.estimate(c, []) == pytest.approx(
        DEFAULT_OVERHEAD_SECONDS + 20 * DEFAULT_SECONDS_PER_EPOCH["yolov8s-seg@640"]
    )
    pilot = tmp_path / "pilot_costs.json"
    pilot.write_text(json.dumps({"overhead_seconds": 10.0, "seconds_per_epoch": {"yolov8s-seg@640": 5.0}}))
    cm = CostModel.from_pilot(pilot)
    assert cm.source == "pilot" and cm.estimate(c, []) == pytest.approx(10 + 20 * 5.0)
    assert CostModel.from_pilot(tmp_path / "missing.json").source == "defaults"
    assert cm.validation_seconds == DEFAULT_VALIDATION_SECONDS  # optional pilot key, absent here
    s640 = cfg(model="yolov8s-seg", imgsz=640, epochs=20)
    # a curve with >= 2 points: seconds per epoch = mean gap between epoch ends (7.123456 in the helper),
    # NOT (gpu - overhead) / epochs = (210 - 10) / 20 = 10 -> replaces the prior for s@640 ...
    hist = [record(0, s640, gpu=210.0)]
    assert cm.per_epoch("yolov8s-seg", 640, hist) == (pytest.approx(7.123456), "this search")
    assert cm.estimate(c, hist) == pytest.approx(10 + 20 * 7.123456)
    # ... and scales unseen keys by observed/prior
    n512 = TrialConfig(**cfg(epochs=10))
    assert cm.per_epoch("yolov8n-seg", 512, hist)[1] == "scaled"
    assert cm.estimate(n512, hist) == pytest.approx(
        10 + 10 * DEFAULT_SECONDS_PER_EPOCH["yolov8n-seg@512"] * 7.123456 / 5.0
    )
    # fewer than two curve points -> fall back to (gpu - overhead) / epochs_completed
    one_point = [record(0, s640, gpu=210.0, epochs_done=20, n_points=1)]
    assert cm.estimate(c, one_point) == pytest.approx(10 + 20 * 10.0)
    # several trials of one key: one value per trial, averaged
    two = [record(0, s640, gpu=210.0), record(1, s640 | {"epochs": 10}, gpu=110.0, n_points=1)]
    assert cm.observed_seconds_per_epoch(two)["yolov8s-seg@640"] == pytest.approx((7.123456 + 10.0) / 2)
    # only completed/truncated trials count: failed or timed-out ones are ignored, even with a curve
    failed = [
        record(0, cfg(), status=TrialStatus.FAILED_OOM, epochs_done=0, gpu=30.0),
        record(1, cfg(epochs=20), status=TrialStatus.FAILED_ERROR, epochs_done=3, gpu=900.0),
        record(2, cfg(epochs=30), status=TrialStatus.TIMEOUT, epochs_done=5, gpu=900.0),
    ]
    assert cm.observed_seconds_per_epoch(failed) == {}
    assert cm.estimate(n512, failed) == cm.estimate(n512, [])
    truncated = [record(0, s640, status=TrialStatus.TRUNCATED, epochs_done=7, gpu=80.0)]
    assert cm.per_epoch("yolov8s-seg", 640, truncated) == (pytest.approx(7.123456), "this search")


def test_validation_estimate_and_soft_stop_reserve(tmp_path: Path) -> None:
    from cilia_agent.trainers._train_worker import RESERVE_FACTOR, RESERVE_MARGIN_SECONDS

    cm = CostModel.from_pilot(None)
    assert cm.validation_estimate([]) == DEFAULT_VALIDATION_SECONDS
    assert cm.soft_stop_reserve([]) == pytest.approx(
        RESERVE_FACTOR * DEFAULT_VALIDATION_SECONDS + RESERVE_MARGIN_SECONDS
    )
    # tail after the last epoch end = final re-validation + exit: 100 - 10 * 7.123456 = 28.77 s and
    # 120 - 7 * 7.123456 = 70.14 s; like the worker (slowest epoch) the largest one counts
    hist = [
        record(0, cfg(), gpu=100.0),
        record(1, cfg(epochs=20), status=TrialStatus.TRUNCATED, epochs_done=7, gpu=120.0),
        record(2, cfg(epochs=30), status=TrialStatus.FAILED_ERROR, epochs_done=3, gpu=900.0),  # ignored
    ]
    assert cm.validation_estimate(hist) == pytest.approx(120.0 - 7 * 7.123456)
    assert cm.soft_stop_reserve(hist) == pytest.approx(10.0 + 1.5 * (120.0 - 7 * 7.123456))
    assert cm.fits(100.0, 17.5, 117.5) and not cm.fits(100.0, 17.5, 117.4)
    pilot = tmp_path / "pilot_costs.json"
    pilot.write_text(json.dumps({"overhead_seconds": 10.0, "validation_seconds": 3.0}))
    assert CostModel.from_pilot(pilot).soft_stop_reserve([]) == pytest.approx(10.0 + 1.5 * 3.0)


def test_check_config_tool(space: SearchSpace) -> None:
    cm = CostModel.from_pilot(None)
    hist = [record(0, cfg())]
    ok = check_config(cfg(imgsz=640), space, hist, budget(remaining=50.0), cm)
    assert ok["valid"] and ok["fits_remaining_budget"] is False and ok["remaining_gpu_seconds"] == 50.0
    # fits_remaining_budget includes the trainer's soft-stop reserve: estimate + reserve <= remaining
    est, reserve = ok["estimated_gpu_seconds"], ok["soft_stop_reserve_seconds"]
    assert reserve == round(cm.soft_stop_reserve(hist), 1) and reserve > 10.0
    just_enough = check_config(cfg(imgsz=640), space, hist, budget(remaining=est + reserve + 0.1), cm)
    assert just_enough["fits_remaining_budget"] is True
    estimate_only = check_config(cfg(imgsz=640), space, hist, budget(remaining=est + reserve - 1.0), cm)
    assert estimate_only["fits_remaining_budget"] is False  # the estimate alone would fit
    dup = check_config(cfg(), space, hist, budget(), cm)
    assert dup["valid"] is False and dup["duplicate_of"] == "t00" and "duplicate of t00" in dup["errors"][-1]
    bad = check_config(cfg(imgsz=999), space, hist, budget(), cm)
    assert (
        bad["valid"] is False
        and bad["estimated_gpu_seconds"] is None
        and bad["fits_remaining_budget"] is None
    )
    assert set(ok) == {
        "valid",
        "errors",
        "duplicate_of",
        "estimated_gpu_seconds",
        "soft_stop_reserve_seconds",
        "remaining_gpu_seconds",
        "fits_remaining_budget",
    }


# --- client -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "url", ["http://10.0.0.5:11434", "http://0.0.0.0:11434", "http://example.com", "ftp://127.0.0.1"]
)
def test_client_refuses_non_loopback(url: str) -> None:
    with pytest.raises(ValueError, match="loopback"):
        OllamaClient(url, "m")


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://localhost:11434/", "http://[::1]:11434"])
def test_client_accepts_loopback(url: str) -> None:
    assert OllamaClient(url, "m").base_url.startswith("http")


PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def test_client_ignores_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """trust_env=False: proxy variables (or macOS system proxies) can never route a prompt off the machine.

    Needs a real socket: httpx skips environment proxies whenever an explicit transport is passed, so a
    MockTransport could not show the difference. The server listens on 127.0.0.1 only, on a free port,
    and is shut down at the end of the test."""
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            hits.append(self.path)
            body = json.dumps({"models": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    with socket.socket() as probe:  # a free loopback port with nothing listening = an unreachable proxy
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
    for var in PROXY_VARS:
        monkeypatch.setenv(var, f"http://127.0.0.1:{dead_port}")
    for var in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(llm_client, "BACKOFF_SECONDS", 0.0)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        # the environment really is poisoned: a default httpx client goes to the dead proxy and fails
        with pytest.raises(httpx.TransportError), httpx.Client(timeout=5) as default_client:
            default_client.get(f"{url}/api/ps")
        assert hits == []
        # our client ignores the proxy variables and reaches the loopback server directly
        assert OllamaClient(url, "m:1", timeout_seconds=5).loaded_models() == []
        assert hits == ["/api/ps"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_agent_import_does_not_load_ultralytics_or_torch() -> None:
    """The agent imports the worker's reserve rule; that must not pull Ultralytics into the parent."""
    import subprocess
    import sys

    code = (
        "import sys, cilia_agent.agent.llm_searcher, cilia_agent.agent.scripted; "
        "print(sorted(m for m in ('ultralytics', 'torch') if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "[]"


REAL_HTTPX_CLIENT = httpx.Client


def _mock_http(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    def client(**kw):
        return REAL_HTTPX_CLIENT(transport=httpx.MockTransport(handler), **kw)

    monkeypatch.setattr(llm_client.httpx, "Client", client)
    monkeypatch.setattr(llm_client, "BACKOFF_SECONDS", 0.0)


def test_client_request_body_usage_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict] = []
    replies = [
        {
            "message": {"content": '{"a": 1}'},
            "done_reason": "stop",
            "prompt_eval_count": 1200,
            "eval_count": 80,
            "total_duration": 5_000_000_000,
            "load_duration": 2_000_000_000,
        },
        {
            "message": {"content": '{"a": '},
            "done_reason": "length",
            "prompt_eval_count": 100,
            "eval_count": 9,
        },
        {"message": {"content": "{}"}, "done_reason": "stop", "prompt_eval_count": 14400, "eval_count": 2},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(sent) - 1])

    _mock_http(monkeypatch, handler)
    client = OllamaClient("http://127.0.0.1:11434", "qwen3.5:9b-q4_K_M", num_ctx=16384)
    resp = client.chat([{"role": "user", "content": "hi"}], schema={"type": "object"}, seed=7)
    body = sent[0]
    assert body["stream"] is False and body["think"] is False and body["keep_alive"] == 0
    assert body["truncate"] is False and body["shift"] is False and body["format"] == {"type": "object"}
    assert body["options"] == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "num_ctx": 16384,
        "seed": 7,
    }
    assert resp.content == '{"a": 1}' and resp.usage.calls == 1 and resp.usage.prompt_tokens == 1200
    assert resp.usage.wall_seconds == pytest.approx(3.0) and resp.usage.load_seconds == pytest.approx(2.0)
    with pytest.raises(LLMError, match="done_reason"):
        client.chat([{"role": "user", "content": "hi"}], schema={}, seed=7)
    with pytest.raises(LLMError, match="14400 tokens"):
        client.chat([{"role": "user", "content": "hi"}], schema={}, seed=7)


def test_client_retries_transport_errors_only(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"models": [{"name": "m:1", "model": "m:1"}]})

    _mock_http(monkeypatch, flaky)
    assert OllamaClient("http://127.0.0.1:11434", "m:1").loaded_models() == ["m:1"] and attempts["n"] == 3

    attempts["n"] = -10  # always failing
    with pytest.raises(LLMError, match="cannot reach"):
        OllamaClient("http://127.0.0.1:11434", "m:1").loaded_models()

    calls = {"n": 0}

    def http_error(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, json={"error": "model not found"})

    _mock_http(monkeypatch, http_error)
    with pytest.raises(LLMError, match="HTTP 404"):
        OllamaClient("http://127.0.0.1:11434", "m:1").loaded_models()
    assert calls["n"] == 1  # HTTP errors are not retried


def test_verify_model_checks_presence_and_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3.5:9b-q4_K_M",
                        "model": "qwen3.5:9b-q4_K_M",
                        "digest": "56671c2ab938ffff",
                        "size": 1,
                    }
                ]
            },
        )

    _mock_http(monkeypatch, handler)
    ok = OllamaClient("http://127.0.0.1:11434", "qwen3.5:9b-q4_K_M", expected_digest_prefix="56671c2ab938")
    info = ok.verify_model()
    assert info["digest"].startswith("56671c2ab938") and info["server_version"] == "0.40.21"
    with pytest.raises(LLMError, match="expected prefix"):
        OllamaClient(
            "http://127.0.0.1:11434", "qwen3.5:9b-q4_K_M", expected_digest_prefix="abc"
        ).verify_model()
    with pytest.raises(LLMError, match="not installed"):
        OllamaClient("http://127.0.0.1:11434", "other:1b").verify_model()


def test_fake_client_script_kinds() -> None:
    fake = FakeLLMClient(["raw", {"k": 1}, lambda msgs: f"n={len(msgs)}"])
    msgs = [{"role": "user", "content": "x"}]
    assert [fake.chat(msgs, schema={}, seed=i).content for i in range(3)] == ["raw", '{"k": 1}', "n=1"]
    msgs[0]["content"] = "mutated"
    assert fake.calls[0][0]["content"] == "x"  # deep copies
    with pytest.raises(LLMError):
        fake.chat(msgs, schema={}, seed=3)
