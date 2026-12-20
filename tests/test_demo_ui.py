"""Synthetic tests for scripts/demo_ui.py (the viva demo page). No real runs, no LLM, no training.

Small fixture runs are written to tmp_path in the same format as campaign.run_one writes them (TrialRecord
lines in trials.jsonl, searcher transcript lines in llm_transcript.jsonl, manifest.json, search_result.json).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import demo_ui as ui  # noqa: E402

from cilia_agent.agent.prompts import repair_message, tool_result_message  # noqa: E402
from cilia_agent.core.types import (  # noqa: E402
    BudgetEntry,
    EpochPoint,
    Plan,
    TrainResult,
    TrialConfig,
    TrialRecord,
    TrialStatus,
)

PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)
CFG30 = {"model": "yolov8s-seg", "imgsz": 640, "epochs": 30, "lr0": 0.001, "augmentation_profile": "light"}
CFG20 = {**CFG30, "epochs": 20}


def _usage(calls: int = 1) -> dict[str, Any]:
    return {
        "calls": calls,
        "prompt_tokens": 100,
        "output_tokens": 20,
        "wall_seconds": 1.5,
        "load_seconds": 0.0,
        "invalid_actions": 0,
        "repairs": 0,
    }


def _reply(action: str, cfg: dict[str, Any] | None = None, reasoning: str = "because", **plan: Any) -> str:
    return json.dumps(
        {
            "reasoning": reasoning,
            "action": action,
            "config": cfg,
            "trial_id": plan.pop("trial_id", None),
            "hypothesis": plan.get("hypothesis"),
            "expected_effect": plan.get("expected_effect"),
            "expected_val_map": plan.get("expected_val_map"),
        }
    )


def _entry(kind: str, ti: int, last: str, content: str, n: int = 2) -> dict[str, Any]:
    return {
        "kind": kind,
        "trial_index": ti,
        "messages_sent_count": n,
        "seed": 1000,
        "last_message": last,
        "response_content": content,
        "usage": _usage(),
        "error": None,
    }


def _check(est: float, fits: bool, remaining: float = 475.0) -> dict[str, Any]:
    return {
        "valid": True,
        "errors": [],
        "duplicate_of": None,
        "estimated_gpu_seconds": est,
        "soft_stop_reserve_seconds": 40.0,
        "remaining_gpu_seconds": remaining,
        "fits_remaining_budget": fits,
    }


def transcript(reasoning: str = "baseline first") -> list[dict[str, Any]]:
    """t00: check (does not fit) -> check (fits) -> invalid reply -> repair -> run_trial; reflection."""
    run = _reply(
        "run_trial",
        CFG20,
        reasoning="fits now",
        hypothesis="s/640 should beat nothing",
        expected_effect="a baseline",
        expected_val_map=0.3,
    )
    return [
        _entry(
            "decision",
            0,
            "DECISION for the next trial (t00)\n\nBUDGET",
            _reply("check_config", CFG30, reasoning),
        ),
        _entry(
            "decision",
            0,
            tool_result_message("check_config", _check(451.3, False), 5),
            _reply("check_config", CFG20),
            4,
        ),
        _entry(
            "decision", 0, tool_result_message("check_config", _check(302.3, True), 4), '{"action": "fly"}', 6
        ),
        _entry("decision", 0, repair_message(["unknown action 'fly'"], 3), run, 8),
        _entry(
            "reflection",
            0,
            "REFLECTION on trial t00",
            json.dumps({"lesson": "s/640 works", "hypothesis_supported": "yes"}),
        ),
    ]


def record(index: int = 0, score: float = 0.35, cfg: dict[str, Any] = CFG20) -> TrialRecord:
    curve = [EpochPoint(epoch=e, seconds=10.0 * e, val_mask_map50_95=score * e / 3) for e in (1, 2, 3)]
    return TrialRecord(
        campaign_id="viva_20990101-000000",
        method="llm_reflection",
        repeat=0,
        trial_index=index,
        trial_id=f"llm_reflection-r0-t{index:02d}",
        seed=1,
        trainer_kind="mock",
        config=TrialConfig(**cfg),
        plan=Plan(hypothesis="s/640 should beat nothing", expected_effect="a baseline", expected_val_map=0.3),
        result=TrainResult(
            status=TrialStatus.COMPLETED,
            gpu_seconds=300.0,
            epochs_completed=cfg["epochs"],
            val_mask_map50_95=score,
            val_mask_map50=0.7,
            curve=curve,
        ),
        budget=BudgetEntry(
            total_gpu_seconds=900,
            granted_gpu_seconds=900,
            charged_gpu_seconds=300,
            remaining_before=900,
            remaining_after=600,
            overrun_seconds=0,
        ),
        reflection="s/640 works",
        hypothesis_supported="yes",
        started_at="2099-01-01T00:00:00+00:00",
        ended_at="2099-01-01T00:05:00+00:00",
        wall_seconds=300,
    )


def make_run(
    tmp_path: Path,
    *,
    trainer: str = "mock",
    data: dict[str, Any] | None = None,
    finished: bool = True,
    with_transcript: bool = True,
    reasoning: str = "baseline first",
    entries: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    stop_reason: str = "budget_exhausted",
) -> Path:
    run = tmp_path / "campaigns" / "viva_20990101-000000" / "llm_reflection" / "r0"
    run.mkdir(parents=True)
    manifest = {
        "campaign_id": "viva_20990101-000000",
        "method": "llm_reflection",
        "repeat": 0,
        "trainer_kind": trainer,
        "device": None if trainer == "mock" else "mps",
        "data": data,
        "budget_gpu_seconds": 900,
        "min_trial_seconds": 130,
        "space_size": 108,
        "started_at": "2099-01-01T00:00:00+00:00",
        "llm": {
            "model": "qwen3.5:9b-q4_K_M",
            "digest": "56671c2ab9385f9cfcb4",
            "server_version": "0.40.21",
            "details": {"parameter_size": "9.0B"},
            "settings": {"base_url": "http://127.0.0.1:11434", "task_description": None},
            "client": "Narrator",
        },
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "trials.jsonl").write_text(record().model_dump_json() + "\n", encoding="utf-8")
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events or []), encoding="utf-8")
    if with_transcript:
        lines = entries if entries is not None else transcript(reasoning)
        (run / "llm_transcript.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8"
        )
    if finished:
        sr = {
            "selected_trial_id": "llm_reflection-r0-t00",
            "selected_val_mask_map50_95": 0.35,
            "n_trials": 1,
            "gpu_seconds_used": 300.0,
            "stop_reason": stop_reason,
            "llm": _usage(5),
        }
        (run / "search_result.json").write_text(json.dumps(sr), encoding="utf-8")
    return run


def public_dataset(tmp_path: Path) -> Path:
    """A tiny YOLO dataset in a folder named like BBBC038 (public), returns its data.yaml."""
    root = tmp_path / "datasets" / "bbbc038" / "yolo_v1"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / f"img_{split}.png").write_bytes(PNG_1PX)
        (root / "labels" / split / f"img_{split}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n")
    y = root / "data.yaml"
    y.write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: nucleus\n")
    return y


def gallery(tmp_path: Path, name: str = "bbbc038_demo", dataset_name: str = "bbbc038") -> Path:
    g = tmp_path / "vis" / name
    g.mkdir(parents=True)
    (g / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_name": dataset_name,
                "split": "val",
                "n_images_evaluated": 10,
                "argv": [
                    "--weights",
                    "agent_best=campaigns/viva_20990101-000000/llm_reflection/r0/x/best.pt",
                ],
            }
        )
    )
    (g / "contact_agent_best.png").write_bytes(PNG_1PX)
    (g / "index.html").write_text("<html></html>")
    return g


# --- parsing -----------------------------------------------------------------------------------------------
def test_transcript_steps_tool_results_repairs_and_reflection():
    decisions, reflections = ui.parse_transcript(transcript())
    assert len(decisions) == 1 and decisions[0].trial_index == 0
    steps = decisions[0].steps
    assert [s.action for s in steps] == ["check_config", "check_config", "invalid", "run_trial"]
    assert steps[0].tone == "bad"  # the sum check_config tests: estimate + reserve > remaining
    assert steps[0].result == "valid, but does NOT fit: ~451 + 40 s reserve = 491 s > 475 s remaining"
    assert steps[1].changes == ["epochs 30 → 20"]
    assert "fits the remaining 475 s" in steps[1].result and steps[1].tone == "good"
    assert steps[2].rejected == ["unknown action 'fly'"] and not steps[2].repair
    assert steps[3].repair and steps[3].config == CFG20 and steps[3].result == ""
    assert reflections[0].lesson == "s/640 works" and reflections[0].supported == "yes"


def test_get_trial_curve_duplicate_and_runner_rejection():
    curve = {
        "trial_id": "t00",
        "points": [{"epoch": 1, "val_mask_map50_95": 0.1}, {"epoch": 2, "val_mask_map50_95": 0.2}],
    }
    dup = {**_check(60, True), "valid": False, "duplicate_of": "t00", "errors": ["duplicate of t00"]}
    state = "DECISION for the next trial (t01)\n\nYour previous proposal was rejected by the runner:\n- dup cfg\n\nok"
    entries = [
        _entry("decision", 1, state, _reply("get_trial_curve", None, trial_id="t00")),
        _entry(
            "decision", 1, tool_result_message("get_trial_curve", curve, 5), _reply("check_config", CFG20), 4
        ),
        _entry("decision", 1, tool_result_message("check_config", dup, 4), _reply("stop"), 6),
    ]
    (d,), _ = ui.parse_transcript(entries)
    assert d.runner_rejected == ["dup cfg"]
    assert (
        d.steps[0].curve_of == "t00" and "2 epochs" in d.steps[0].result and "best 0.200" in d.steps[0].result
    )
    assert "same configuration as t00" in d.steps[1].result and d.steps[1].tone == "bad"
    assert d.steps[2].action == "stop"


def test_console_lines_of_viva_demo_are_parsed_live():
    lines = [
        "method llm_reflection: budget 900 GPU s, min trial 130 s",
        "",
        "DECISION for the next trial (t00)",
        "    LLM   8.6 s -> check_config s/640/30ep/lr0.001/light",
        "               reasoning: try 640",
        "    tool check_config: valid=True, ~451.3 GPU s, does NOT fit the remaining 475.0 s",
        "    LLM   9.1 s -> check_config s/640/20ep/lr0.001/light",
        "               reasoning: fewer epochs",
        "and a second line",
        "    tool check_config: valid=True, ~302.3 GPU s, fits the remaining 475.0 s",
        "    repair requested: - something wrong",
        "    LLM  12.2 s -> run_trial s/640/20ep/lr0.001/light",
        "    LLM   6.4 s -> reflection (hypothesis supported: no)",
        "  == trial t00: s/640/20ep/lr0.001/light",
        "",
        "DECISION for the next trial (t01)",
    ]
    decisions, reflections = ui.parse_console(lines)
    assert [d.trial_index for d in decisions] == [0, 1]
    s = decisions[0].steps
    assert [x.action for x in s] == ["check_config", "check_config", "run_trial"]
    assert s[0].result == (  # the console line has no reserve, so the page does not compare 451 with 475
        "valid, but does NOT fit the remaining 475 s (estimate ~451 s plus the end-of-run reserve)"
    )
    assert s[1].changes == ["epochs 30 → 20"] and "fits the remaining 475 s" in s[1].result
    assert s[1].reasoning == "fewer epochs and a second line" and s[1].rejected == ["something wrong"]
    assert s[2].repair and s[2].seconds == pytest.approx(12.2)
    assert reflections[0].supported == "no" and decisions[1].steps == []


def test_not_fit_text_keeps_a_visible_difference_after_rounding():
    text, tone = ui.describe_tool("check_config", _check(435.4, False, 475.0))
    assert tone == "bad" and text.endswith("~435.4 + 40.0 s reserve = 475.4 s > 475.0 s remaining")


BAD_CFG = {**CFG20, "model": "yolov9x-seg"}
RUN_OK = _reply(
    "run_trial", CFG20, hypothesis="h", expected_effect="e", expected_val_map=0.3, reasoning="valid now"
)


def failed_then_ok() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """t00: run_trial (bad) -> repair -> run_trial (bad) -> repair -> run_trial (bad) = max_repairs; then a
    new decision for the same t00 that trains. Transcript entries and the matching events.jsonl lines."""
    bad = _reply("run_trial", BAD_CFG, hypothesis="h", expected_effect="e", expected_val_map=0.3)
    errs = ["model 'yolov9x-seg' is not in the search space"]
    entries = [
        _entry("decision", 0, "DECISION for the next trial (t00)\n\nBUDGET", bad),
        _entry("decision", 0, repair_message(errs, 4), bad, 4),
        _entry("decision", 0, repair_message(errs, 3), bad, 6),
        _entry("decision", 0, "DECISION for the next trial (t00)\n\nBUDGET", RUN_OK),
        _entry(
            "reflection",
            0,
            "REFLECTION on trial t00",
            json.dumps({"lesson": "ok", "hypothesis_supported": "yes"}),
        ),
    ]
    events = [
        {
            "t": "2099-01-01T00:00:00+00:00",
            "event": "proposal_failed",
            "reason": "max_repairs",
            "rejected": [{"raw": bad, "errors": errs}] * 3,
        }
    ]
    return entries, events


def test_failed_decision_is_marked_with_its_reason_from_events(tmp_path):
    entries, events = failed_then_ok()
    decisions, _ = ui.parse_transcript(entries)
    assert [d.trial_index for d in decisions] == [0, 0] and not decisions[0].failed  # parsing alone
    ui.mark_outcomes(decisions, events, trial_indices=[0], search_over=True)
    first, second = decisions
    assert first.failed and first.fail_reason == "max_repairs" and not first.last_attempt
    assert first.fail_errors == ["model 'yolov9x-seg' is not in the search space"]
    assert first.steps[-1].action == "run_trial" and first.steps[-1].rejected == []  # never answered
    assert not second.failed

    run = make_run(tmp_path, entries=entries, events=events)
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert (
        "decision failed (max_repairs: still invalid after the allowed repairs): no GPU charged, "
        "the agent is asked again" in page
    )
    assert "not accepted: model &#x27;yolov9x-seg&#x27; is not in the search space</div>" in page
    assert "1 failed decision (no GPU charged)" in page
    assert "events.jsonl" in page.split("<footer>")[1]  # listed: its data is shown


def test_last_decisions_fail_when_the_search_ends_on_proposal_failures(tmp_path):
    t01 = "DECISION for the next trial (t01)\n\nBUDGET"
    entries = [
        *transcript(),
        _entry("decision", 1, t01, _reply("check_config", CFG30)),
        _entry(
            "decision",
            1,
            tool_result_message("check_config", _check(451.3, False), 0),
            _reply("check_config", CFG20),
            4,
        ),
        {**_entry("decision", 1, t01, "x"), "response_content": None, "usage": None, "error": "timed out"},
    ]
    events = [
        {"event": "proposal_failed", "reason": "max_turns", "rejected": []},
        {"event": "proposal_failed", "reason": "llm_error: timed out", "rejected": []},
    ]
    run = make_run(tmp_path, entries=entries, events=events, stop_reason="proposal_failures")
    view = ui.load_run(run, public_yamls=())
    d1 = [d for d in view.decisions if d.trial_index == 1]
    assert [(d.failed, d.fail_reason, d.last_attempt) for d in d1] == [
        (True, "max_turns", False),
        (True, "llm_error: timed out", True),
    ]
    assert not view.decisions[0].failed  # t00 trained
    page = ui.render_page(view)
    end = page.split('id="end"')[1]
    assert "End of the search: three failed decisions in a row" in end
    assert "decision failed (max_turns: no run_trial within the allowed LLM calls): no GPU charged" in end
    assert "decision failed (llm_error: timed out): no GPU charged, the search ended after it" in end

    no_events = make_run(tmp_path / "b", entries=entries, stop_reason="proposal_failures")
    view = ui.load_run(no_events, public_yamls=())  # without events.jsonl: still failed, reason unknown
    assert [d.failed for d in view.decisions] == [False, True, True]
    assert "decision failed: no GPU charged" in ui.render_page(view)
    assert "events.jsonl" not in ui.render_page(view).split("<footer>")[1]


def test_console_decisions_are_marked_failed_live(tmp_path):
    run = make_run(tmp_path, finished=False, with_transcript=False, events=failed_then_ok()[1])
    (run / "trials.jsonl").write_text("")
    console = [
        "DECISION for the next trial (t00)",
        "    LLM   1.0 s -> run_trial n/512/10ep/lr0.001/light",
        "    repair requested: - bad",
        "    LLM   1.0 s -> run_trial n/512/10ep/lr0.001/light",
        "DECISION for the next trial (t00)",
        "    LLM   2.0 s -> check_config n/512/10ep/lr0.001/light",
    ]
    view = ui.load_run(run, console=console, public_yamls=())
    assert [d.failed for d in view.decisions] == [True, False]  # the current one is still going
    page = ui.render_page(view, live=True)
    assert "decision failed (max_repairs" in page and "The agent is thinking" in page


def test_runner_rejection_is_not_a_failed_decision(tmp_path):
    state = (
        "DECISION for the next trial (t00)\n\nYour previous proposal was rejected by the runner:\n- dup\n\nok"
    )
    entries = [
        _entry("decision", 0, "DECISION for the next trial (t00)\n\nBUDGET", RUN_OK),
        _entry("decision", 0, state, RUN_OK),
    ]
    decisions, _ = ui.parse_transcript(entries)
    ui.mark_outcomes(
        decisions, [{"event": "rejected", "errors": ["dup"]}], trial_indices=[0], search_over=True
    )
    assert not any(d.failed for d in decisions) and decisions[1].runner_rejected == ["dup"]
    decisions, _ = ui.parse_transcript(entries)
    ui.mark_outcomes(decisions, [], trial_indices=[0], search_over=True)  # no events: read from the state
    assert not any(d.failed for d in decisions)


def test_truncated_last_jsonl_line_is_skipped(tmp_path):
    run = make_run(tmp_path, finished=False)
    with (run / "trials.jsonl").open("a", encoding="utf-8") as f:
        f.write(record(1, 0.4).model_dump_json()[:120])  # a line still being written
    with (run / "llm_transcript.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"kind": "decision", "trial_')
    view = ui.load_run(run, public_yamls=())
    assert len(view.records) == 1 and view.skipped_lines == 2
    page = ui.render_page(view, live=True)
    assert "2 incomplete line(s) skipped" in page


def test_missing_files_are_tolerated(tmp_path):
    run = tmp_path / "empty_run"
    run.mkdir()
    (run / "trials.jsonl").write_text("")
    view = ui.load_run(run, public_yamls=())
    page = ui.render_page(view)
    assert "INCOMPLETE" in page and "no trial yet" in page


# --- page content ------------------------------------------------------------------------------------------
def test_llm_text_is_html_escaped_and_home_paths_are_scrubbed(tmp_path):
    evil = f"<script>alert(1)</script> & see {Path.home()}/secret g0a1b2c3d_f0a1b2"
    run = make_run(tmp_path, reasoning=evil)
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert "<script>alert(1)" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; see ~/secret [image id]" in page
    assert str(Path.home()) not in page


def test_mock_run_shows_synthetic_banner_and_no_images(tmp_path):
    run = make_run(tmp_path)
    page = ui.render_page(ui.load_run(run, gallery_dir=gallery(tmp_path), public_yamls=()))
    assert "SYNTHETIC scores (MockTrainer formula) - not real training" in page
    assert "<img" not in page and "No masks: synthetic run" in page
    assert "qwen3.5:9b-q4_K_M" in page and "56671c2ab938" in page and "local Ollama, loopback only" in page
    assert "check_config" in page and "agent changed the config: epochs 30 → 20" in page
    assert "hypothesis supported: yes" in page and "FINISHED" in page


def test_refresh_js_only_while_running(tmp_path):
    running = ui.load_run(make_run(tmp_path / "a", finished=False), public_yamls=())
    live = ui.render_page(running, live=True)
    assert "location.reload" in live and 'id="follow"' in live and "RUNNING" in live
    assert "data-latest" in live
    finished = ui.render_page(ui.load_run(make_run(tmp_path / "b"), public_yamls=()))
    assert "location.reload" not in finished and 'id="follow"' not in finished
    assert "sessionStorage" in finished  # the final page only restores the scroll position
    snapshot = ui.render_page(running, live=False)
    assert "location.reload" not in snapshot and "INCOMPLETE" in snapshot


def test_live_page_without_transcript_uses_console(tmp_path):
    run = make_run(tmp_path, finished=False, with_transcript=False)
    console = [
        "DECISION for the next trial (t00)",
        "    LLM   1.0 s -> run_trial s/640/20ep/lr0.001/light",
        "DECISION for the next trial (t01)",
        "    LLM   2.0 s -> check_config n/512/10ep/lr0.001/light",
        "               reasoning: cheaper next",
    ]
    view = ui.load_run(run, console=console, public_yamls=())
    assert view.steps_source == "console"
    page = ui.render_page(view, live=True)
    assert "Next decision (in progress)" in page and "cheaper next" in page
    assert "The agent is thinking" in page

    ended = ui.render_page(view, live=False, failed=True)  # the final page of a run that crashed
    assert "ENDED WITH AN ERROR" in ended and "Last decision (the search did not finish)" in ended
    assert "The search ended here (error or interrupted)." in ended
    assert "Next decision (in progress)" not in ended and "The agent is thinking" not in ended

    stopping = console[:2] + ["DECISION for the next trial (t01)", "    LLM   2.0 s -> stop "]
    page = ui.render_page(ui.load_run(run, console=stopping, public_yamls=()), live=True)
    assert "The agent decided to stop; writing the results ..." in page and "is thinking" not in page


def test_server_failure_run_is_an_end_not_a_running_run(tmp_path, capsys):
    run = make_run(tmp_path)
    (run / "search_result.json").replace(run / ui.FAILURE_RESULT)  # as campaign.run_one does
    manifest = json.loads((run / "manifest.json").read_text())
    (run / "manifest.json").write_text(json.dumps({**manifest, "status": "llm_server_failure"}))
    (run / "trials.jsonl").write_text("")
    assert ui.run_state(run) == "error"
    assert ui.main(["show", str(run), "--no-open"]) == 0  # returns at once although the files are fresh
    page = (run / "demo.html").read_text(encoding="utf-8")
    assert "ENDED WITH AN ERROR" in page and "LLM server (Ollama) failed" in page
    assert "location.reload" not in page and "Next decision (in progress)" not in page
    assert "The search ended here: the LLM server failed" in page
    assert "page:" in capsys.readouterr().out


def test_run_state_waits_for_the_transcript_after_the_result(tmp_path):
    import os
    import time

    run = make_run(tmp_path)
    assert ui.run_state(run) == "complete"  # no status at all: not written by campaign.run_one
    manifest = json.loads((run / "manifest.json").read_text())
    for status, expected in (("running", "open"), ("complete", "complete")):
        (run / "manifest.json").write_text(json.dumps({**manifest, "status": status}))
        assert ui.run_state(run) == expected
    (run / "manifest.json").write_text(json.dumps({**manifest, "status": "running"}))
    old = time.time() - 2 * ui.RESULT_GRACE_S
    os.utime(run / "search_result.json", (old, old))
    assert ui.run_state(run) == "complete"  # a crash after the search: do not wait forever
    (run / "search_result.json").unlink()
    assert ui.run_state(run) == "open"


def test_file_values_in_trial_cells_are_escaped_and_odd_epochs_do_not_crash(tmp_path):
    run = make_run(tmp_path)
    rec = json.loads((run / "trials.jsonl").read_text())
    rec["result"]["epochs_completed"] = "<img src=x onerror=alert(1)>"
    rec["config"]["epochs"] = "<b>20</b>"
    rec["result"]["curve"].append("not a point")
    (run / "trials.jsonl").write_text(json.dumps(rec) + "\n")
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert "<img src=x" not in page and "<b>20</b>" not in page
    assert "&lt;img src=x onerror=alert(1)&gt;/&lt;b&gt;20&lt;/b&gt;" in page


def test_coco8_run_is_not_called_bbbc038(tmp_path):
    run = make_run(tmp_path, trainer="ultralytics", data={"builtin": "coco8-seg.yaml"})
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert "public data: coco8-seg" in page and "the images are coco8-seg" in page
    assert "No mask gallery is drawn for coco8" in page and "BBBC038" not in page
    assert "<img" not in page


def test_images_only_for_public_data(tmp_path):
    y = public_dataset(tmp_path)
    sha = ui.data_fingerprint(y, ("train", "val"))["sha256"]
    g = gallery(tmp_path)

    public = make_run(
        tmp_path / "pub", trainer="ultralytics", data={"sha256": sha, "names": {"0": "nucleus"}}
    )
    view = ui.load_run(public, gallery_dir=g, public_yamls=(y,))
    assert (view.data_kind, view.data_key) == ("public", "bbbc038")
    page = ui.render_page(view)
    assert page.count("<img") == 1 and "data:image/png;base64," in page
    assert "REAL training (Ultralytics) on public data: BBBC038v1" in page
    assert "task text still describes the cilia dataset" in page
    rel = ui.rel_href(g / "index.html", public)  # relative: the page source names no home folder
    assert rel.startswith("../") and f'href="{rel}">open the full mask gallery' in page
    assert "file://" not in page and str(Path.home()) not in page

    private = make_run(
        tmp_path / "priv", trainer="ultralytics", data={"sha256": "0" * 64, "names": {"0": "x"}}
    )
    view = ui.load_run(private, gallery_dir=g, public_yamls=(y,))
    assert view.data_kind == "private"
    page = ui.render_page(view)
    assert "<img" not in page and "mask gallery is private (patient data), opened separately" in page
    assert "file://" not in page


def test_gallery_must_be_named_and_declared_public(tmp_path):
    y = public_dataset(tmp_path)
    sha = ui.data_fingerprint(y, ("train", "val"))["sha256"]
    run = make_run(tmp_path, trainer="ultralytics", data={"sha256": sha})
    for g in (gallery(tmp_path / "a", name="main_v1_val"), gallery(tmp_path / "b", dataset_name="cilia")):
        page = ui.render_page(ui.load_run(run, gallery_dir=g, public_yamls=(y,)))
        assert "<img" not in page and "mask gallery is private" in page
    other = gallery(tmp_path / "c")
    (other / "manifest.json").write_text(json.dumps({"dataset_name": "bbbc038", "argv": ["viva_other"]}))
    page = ui.render_page(ui.load_run(run, gallery_dir=other, public_yamls=(y,)))
    assert "<img" in page and "drawn for a different run" in page


def test_show_finds_the_per_run_gallery_copy(tmp_path, monkeypatch):
    y = public_dataset(tmp_path)
    sha = ui.data_fingerprint(y, ("train", "val"))["sha256"]
    run = make_run(tmp_path / "r", trainer="ultralytics", data={"sha256": sha})
    shared = gallery(tmp_path, name="bbbc038_demo")
    (shared / "manifest.json").write_text(json.dumps({"dataset_name": "bbbc038", "argv": ["viva_later"]}))
    monkeypatch.setattr(ui, "DEFAULT_GALLERY", shared)
    view = ui.load_run(run, public_yamls=(y,))  # the shared folder now belongs to another run
    assert view.gallery is None and "No mask gallery for this run" in view.gallery_text

    own = gallery(tmp_path, name="bbbc038_demo_viva_20990101-000000")  # argv names this run
    view = ui.load_run(run, public_yamls=(y,))
    assert view.gallery is not None and view.gallery.warning is None
    assert view.gallery.index_uri == (own / "index.html").resolve().as_uri()
    assert ui.render_page(view).count("<img") == 1


def test_real_keeps_a_per_run_copy_of_the_gallery(tmp_path, monkeypatch):
    shared = gallery(tmp_path, name="bbbc038_demo")
    monkeypatch.setattr(ui, "DEFAULT_GALLERY", shared)
    copy = ui.keep_run_gallery(shared, {"campaign_id": "viva_20990101-000000"})
    assert copy == shared.parent / "bbbc038_demo_viva_20990101-000000"
    assert (copy / "contact_agent_best.png").is_file() and (copy / "manifest.json").is_file()
    assert ui.find_gallery("viva_20990101-000000") == copy
    assert ui.keep_run_gallery(shared, {"campaign_id": "../elsewhere"}) == shared  # not a folder name


def test_coco8_builtin_counts_as_public(tmp_path):
    run = make_run(tmp_path, trainer="ultralytics", data={"builtin": "coco8-seg.yaml"})
    assert ui.load_run(run, public_yamls=()).data_kind == "public"


# --- the 'real' guard --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "~/datasets/cilia/yolo_v1/data.yaml",
        "configs/data.yaml",
        "/data/frames/data.yaml",
        "~/datasets/cilia_bbbc038/data.yaml",  # mentions cilia
        "~/datasets/bbbc038_and_coco8/data.yaml",  # ambiguous
    ],
)
def test_real_refuses_non_public_data(path):
    with pytest.raises(ui.NotPublicData) as e:
        ui.public_data_name(path)
    assert path not in str(e.value) and "yolo_v1" not in str(e.value)  # the message names no path


def test_real_accepts_public_data_and_checks_the_yaml(tmp_path):
    assert ui.public_data_name("coco8-seg.yaml") == "coco8"
    y = public_dataset(tmp_path)
    assert ui.public_data_name(y) == "bbbc038"
    sneaky = tmp_path / "bbbc038_copy" / "data.yaml"
    sneaky.parent.mkdir()
    sneaky.write_text("path: /somewhere/cilia/frames\ntrain: images/train\nval: images/val\n")
    with pytest.raises(ui.NotPublicData):
        ui.public_data_name(sneaky)


def test_real_guard_checks_where_every_split_entry_points(tmp_path):
    def yaml_at(folder: str, text: str) -> Path:
        y = tmp_path / folder / "data.yaml"
        y.parent.mkdir(parents=True)
        y.write_text(text)
        return y

    outside = [
        yaml_at("coco8_x", "path: /data/frames\ntrain: images/train\nval: images/val\n"),  # root not coco8
        yaml_at("bbbc038_z", "train: /data/frames/images/train\nval: images/val\n"),  # absolute split entry
        yaml_at("bbbc038_l", "train: [images/train, /data/frames/images]\nval: images/val\n"),  # list entry
    ]
    listed = yaml_at("bbbc038_t", "train: train.txt\nval: images/val\n")
    (listed.parent / "train.txt").write_text("./images/a.png\n/data/frames/images/b.png\n")  # txt image list
    for y in [*outside, listed]:
        with pytest.raises(ui.NotPublicData) as e:
            ui.public_data_name(y)
        assert "frames" not in str(e.value)
    (listed.parent / "train.txt").write_text("./images/a.png\nimages/b.png\n")
    assert ui.public_data_name(listed) == "bbbc038"
    assert (
        ui.public_data_name(yaml_at("coco8_ok", "path: .\ntrain: images/train\nval: images/val\n")) == "coco8"
    )


def test_cmd_real_passes_an_absolute_data_path(tmp_path, monkeypatch):
    y = public_dataset(tmp_path)
    seen: list[list[str]] = []

    def fake_viva(viva_args, **_):
        seen.append(viva_args)
        return ui.DemoRun(None, 1, [])

    monkeypatch.setattr(ui, "run_viva", fake_viva)
    monkeypatch.chdir(tmp_path)  # not the repository: viva_demo.py runs there and would miss a relative path
    assert ui.main(["real", "--data", "datasets/bbbc038/yolo_v1/data.yaml", "--no-open"]) == 1
    assert seen[-1][seen[-1].index("--data") + 1] == str(y.resolve())
    assert ui.main(["real", "--data", "coco8-seg.yaml", "--no-open"]) == 1  # a built-in name stays as it is
    assert seen[-1][seen[-1].index("--data") + 1] == "coco8-seg.yaml"
    assert ui.main(["real", "--data", "nowhere/coco8/data.yaml", "--no-open"]) == 2  # missing, not a name
    assert len(seen) == 2


def test_cmd_real_refuses_before_starting_anything(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ui, "run_viva", lambda *a, **k: pytest.fail("must not start the demo"))
    rc = ui.main(["real", "--data", str(tmp_path / "cilia" / "data.yaml"), "--no-open"])
    assert rc == 2 and "refused" in capsys.readouterr().err


def test_render_run_writes_demo_html_atomically(tmp_path):
    run = make_run(tmp_path)
    page = ui.render_run(run, public_yamls=())
    assert page == run / "demo.html" and page.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert not (run / "demo.html.tmp").exists()


def test_resolve_run_dir_accepts_campaign_or_search_folder(tmp_path):
    run = make_run(tmp_path)
    assert ui.resolve_run_dir(run.parents[1]) == run
    assert ui.resolve_run_dir(run) == run
    assert ui.resolve_run_dir(tmp_path / "nothing") is None


def test_show_does_not_watch_a_stale_unfinished_run(tmp_path, capsys):
    import os
    import time

    run = make_run(tmp_path, finished=False)
    old = time.time() - 2 * ui.INACTIVE_AFTER_S
    for f in run.rglob("*"):
        os.utime(f, (old, old))
    assert ui.main(["show", str(run.parents[1]), "--no-open"]) == 0  # returns at once: nothing is written
    page = (run / "demo.html").read_text(encoding="utf-8")
    assert "INCOMPLETE" in page and "location.reload" not in page
    assert ui._latest_mtime(run) < time.time() - ui.INACTIVE_AFTER_S  # its own demo.html is not activity
    assert "demo.html" in capsys.readouterr().out


# --- the index of all runs (python scripts/demo_ui.py index) -----------------------------------------------
PRIVATE_DATA = {"sha256": "0" * 64, "names": {"0": "x"}}


def _row(page: str, needle: str) -> str:
    """The table row (<tr>...</tr>) of ``page`` that contains ``needle``."""
    at = page.index(needle)
    return page[page.rindex("<tr>", 0, at) : page.index("</tr>", at) + len("</tr>")]


def _cells(row: str) -> list[str]:
    """The text of each cell of a table row, tags removed, in column order."""
    return [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]


def campaign_run(
    campaigns: Path,
    campaign: str,
    method: str = "llm_reflection",
    repeat: int = 0,
    *,
    trainer: str = "ultralytics",
    data: dict[str, Any] | None = None,
    llm_model: str = "qwen3.5:9b-q4_K_M",
    started: str = "2099-01-01T00:00:00+00:00",
    finished: bool = True,
) -> Path:
    """One run folder as campaign.run_one / run_references write it (no LLM fields for the baselines)."""
    run = campaigns / campaign / method / f"r{repeat}"
    run.mkdir(parents=True)
    llm = method.startswith("llm_")
    ref = method.startswith("ref_")
    rec = json.loads(record().model_dump_json())
    trial_id = f"{method}-r{repeat}-t00"
    rec.update(campaign_id=campaign, method=method, repeat=repeat, trial_id=trial_id, trainer_kind=trainer)
    if not llm:
        rec.update(plan=None, reflection=None, hypothesis_supported=None, llm={**_usage(0), "calls": 0})
    manifest = {
        "campaign_id": campaign,
        "method": method,
        "repeat": repeat,
        "kind": "reference" if ref else "search",
        "trainer_kind": trainer,
        "data": data if data is not None else (None if trainer == "mock" else PRIVATE_DATA),
        "budget_gpu_seconds": None if ref else 900,
        "min_trial_seconds": None if ref else 130,
        "space_size": None if ref else 108,
        "space_dimensions": None if ref else {"model": ["yolov8n-seg", "yolov8s-seg"]},
        "started_at": started,
        "llm": {"model": llm_model, "client": "Narrator", "digest": "56671c2ab938"} if llm else None,
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (run / "trials.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    if finished:
        sr = {
            "selected_trial_id": trial_id,
            "n_trials": 1,
            "gpu_seconds_used": 300.0,
            "stop_reason": "searcher_stop" if ref else "budget_exhausted",
            "llm": _usage(5) if llm else {**_usage(0), "calls": 0},
        }
        (run / "search_result.json").write_text(json.dumps(sr), encoding="utf-8")
    return run


@pytest.fixture
def campaigns(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """A campaigns folder with every kind of run the index knows, and the public data yaml."""
    c = tmp_path / "campaigns"
    y = public_dataset(tmp_path)
    sha = ui.data_fingerprint(y, ("train", "val"))["sha256"]
    monkeypatch.setattr(ui, "DEFAULT_GALLERY", gallery(tmp_path))  # argv names viva_20990101-000000
    for method in ("llm_reflection", "random", "ref_defaults"):
        for k in (0, 1):
            campaign_run(c, "main_v1", method, k)
    (c / "main_v1" / "logs").mkdir()
    (c / "main_v1" / "tpe" / "r0").mkdir(parents=True)  # no trials.jsonl: skipped
    campaign_run(c, "overnight_exploratory_v1", "llm_reflection")
    campaign_run(c, "overnight_exploratory_v1", "tpe")
    campaign_run(c, "_pilot", "llm_reflection")  # skipped
    campaign_run(c, "other_campaign", "random")  # not listed
    campaign_run(c, "viva_20990101-000000", data={"sha256": sha, "names": {"0": "nucleus"}})  # public
    campaign_run(c, "viva_20990101-000001", data=PRIVATE_DATA)  # real training, not public data
    for i in range(7):
        campaign_run(c, f"viva_20990102-00000{i}", trainer="mock", started=f"2099-01-02T00:00:0{i}+00:00")
    campaign_run(
        c, "viva_20990103-000000", trainer="mock", llm_model="fake", started="2099-01-03T00:00:00+00:00"
    )
    summary = tmp_path / "summary_paper.csv"
    summary.write_text(
        "Method,Runs,Val mAP50-95,Test mAP50-95\nLLM + reflection,3,0.342 ± 0.014,0.193 ± 0.016\n"
        "TPE,3,0.339 ± 0.007,0.218 ± 0.013\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ui, "SUMMARY_CSV", summary)
    return c, y


def test_index_discovers_and_classifies_runs(campaigns):
    c, y = campaigns
    entries = ui.load_index(c, public_yamls=(y,))
    got = {(e.campaign, e.method, e.repeat): e.section for e in entries}
    assert not any(k[0] in ("_pilot", "other_campaign") for k in got)
    assert ("main_v1", "tpe", 0) not in got  # no trials.jsonl
    assert [k for k, s in got.items() if s == "main"] == [
        ("main_v1", m, k) for m in ("llm_reflection", "random", "ref_defaults") for k in (0, 1)
    ]
    assert got[("overnight_exploratory_v1", "llm_reflection", 0)] == "overnight"
    assert got[("overnight_exploratory_v1", "tpe", 0)] == "overnight"
    assert got[("viva_20990101-000000", "llm_reflection", 0)] == "public"
    assert got[("viva_20990101-000001", "llm_reflection", 0)] == "private"
    assert sum(s == "synthetic" for s in got.values()) == 8
    kinds = {(e.campaign, e.method): ui.llm_kind(e.view) for e in entries}
    assert kinds[("viva_20990103-000000", "llm_reflection")] == "fake"
    assert kinds[("viva_20990102-000000", "llm_reflection")] == "local"
    assert kinds[("main_v1", "random")] == "none" and kinds[("main_v1", "ref_defaults")] == "none"
    counts = ui.index_counts(entries)
    assert counts["public"] == 1 and counts["public_with_masks"] == 1
    assert (counts["synthetic"], counts["synthetic_shown"], counts["private_viva"]) == (8, 6, 1)


def test_index_sections_links_and_notes(campaigns):
    c, y = campaigns
    index, entries, written = ui.build_index(c, public_yamls=(y,))
    assert index == c / "index.html" and written == len(entries) == 18
    page = index.read_text(encoding="utf-8")
    titles = [
        "Main experiment on cilia (main_v1, frozen, tag results-v1)",
        "Overnight exploratory run on cilia (validation only, 1 repeat)",
        "Public demo data (BBBC038 nuclei, real short training, masks shown)",
        "Synthetic demos (MockTrainer scores are not real)",
        "Start a live demo",
    ]
    where = [page.index(f">{t}</h2>") for t in titles]
    assert where == sorted(where)
    main, overnight, public, synthetic, live = (
        page[a:b] for a, b in zip(where, [*where[1:], len(page)], strict=True)
    )
    assert 'href="main_v1/llm_reflection/r1/demo.html"' in main  # relative: works if the folder moves
    assert 'href="main_v1/ref_defaults/r0/demo.html"' in main
    assert main.count(">open</a>") == 6 and main.count('rowspan="2"') == 3  # grouped by method
    assert main.count("case study in the paper (decision trace table)") == 1
    row_r1 = _cells(_row(main, 'href="main_v1/llm_reflection/r1/demo.html"'))
    assert row_r1[0].startswith("r1") and "case study in the paper" in row_r1[0]
    assert row_r1[1:] == ["1", "300", "0.350", "0.700", "5", "budget used up", "open"]
    # the columns: method, repeat, trials, GPU-s, val mAP50-95, val mAP50, LLM calls, stop reason, page
    assert _cells(_row(main, 'href="main_v1/random/r0/demo.html"')) == [
        *("Random", "r0", "1", "300", "0.350", "0.700", "-", "budget used up", "open")
    ]
    ref_row = _cells(_row(main, 'href="main_v1/ref_defaults/r0/demo.html"'))
    assert ref_row[:2] == ["Ref. defaults", "r0"] and ref_row[6:] == [
        *("-", "fixed configuration, outside the search budget", "open")
    ]
    # the repeat cell links too (a narrow window may hide the 'open' column), and wide tables scroll
    assert '<td><a href="main_v1/random/r1/demo.html">r1</a></td>' in main
    assert page.count('<div class="tablewrap"><table class="idx">') == page.count('<table class="idx">') == 5
    assert "patient data: no images are shown; masks are in a private gallery" in main
    assert "held-out test, evaluated once" in main and "LLM + reflection 0.193 ± 0.016" in main
    assert "TPE 0.218 ± 0.013" in main and "fixed configuration, outside the search budget" in main
    assert overnight.count(">open</a>") == 2 and "case study" not in overnight
    assert _cells(_row(overnight, 'href="overnight_exploratory_v1/tpe/r0/demo.html"')) == [
        *("TPE", "r0", "1", "300", "0.350", "0.700", "-", "budget used up", "open")
    ]
    assert 'href="viva_20990101-000000/llm_reflection/r0/demo.html"' in public
    pub_row = _cells(_row(public, 'href="viva_20990101-000000/llm_reflection/r0/demo.html"'))
    assert pub_row[0].startswith("viva_20990101-000000") and pub_row[1:7] == [
        *("qwen3.5:9b-q4_K_M", "1", "0.350", "0.700", "5", "budget used up")
    ]
    assert "viva_20990101-000001" in public and "not recognised as public" in public
    assert synthetic.count(">open</a>") == 6 and "2 older synthetic runs not listed" in synthetic
    listed = [e.campaign for e in ui._newest_first(e for e in entries if e.section == "synthetic")][:6]
    assert [synthetic.index(cid) for cid in listed] == sorted(synthetic.index(cid) for cid in listed)
    assert listed[0] == "viva_20990103-000000" and "scripted stand-in (--fake-llm)" in synthetic
    assert "viva_20990102-000000" not in synthetic and "viva_20990102-000001" not in synthetic  # the oldest
    for sub in ("quick", "quick --fake-llm", "real --budget 300", "index"):
        assert f".venv/bin/python scripts/demo_ui.py {sub}</code>" in live
    assert "cannot start programs" in live
    real = live.split("demo_ui.py real --budget 300</code>")[1]
    assert "the local LLM decides (Ollama must be running)" in real.split("</div>", 2)[1]
    assert str(tmp_home := Path.home()) not in page and str(c) not in page and "file://" not in page
    assert "http://" not in page and "https://" not in page and tmp_home.as_posix() not in page


def test_index_shows_images_only_for_public_runs(campaigns):
    c, y = campaigns
    image = pytest.importorskip("PIL.Image")
    sheet = ui.DEFAULT_GALLERY / "contact_agent_best.png"
    image.new("RGB", (1600, 900), (30, 90, 200)).save(sheet)  # a real PNG: the index embeds a small JPEG
    index, entries, _ = ui.build_index(c, public_yamls=(y,))
    page = index.read_text(encoding="utf-8")
    assert page.count("<img") == 1
    public = page.split('id="public"')[1].split('id="synthetic"')[0]
    img_row = public.split("<img")[0].rsplit("<tr>", 1)[1]
    assert "viva_20990101-000000" in img_row and "data:image/jpeg;base64," in public
    uri = public.split('src="', 1)[1].split('"', 1)[0]
    import base64
    import io

    thumb = image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert thumb.width == ui.THUMB_WIDTH and abs(thumb.height - 900 * ui.THUMB_WIDTH / 1600) <= 1
    for e in entries:
        run_page = (e.run_dir / "demo.html").read_text(encoding="utf-8")
        assert ("<img" in run_page) == (e.section == "public"), e.run_dir


def test_a_gallery_naming_a_non_public_run_is_never_embedded(campaigns, tmp_path):
    """The fingerprint check on its own: a BBBC038 gallery copy whose manifest names the run (so find_gallery
    would pick it) is still not shown for a run whose data is private or synthetic, nor for main_v1."""
    c, y = campaigns
    for cid in ("viva_20990101-000001", "viva_20990102-000003", "main_v1"):
        g = gallery(tmp_path, name=f"bbbc038_demo_{cid}")
        assert g == ui.run_gallery_dir(cid)
        (g / "manifest.json").write_text(
            json.dumps(
                {"dataset_name": "bbbc038", "split": "val", "argv": [f"agent_best=campaigns/{cid}/x.pt"]}
            )
        )
        assert ui.find_gallery(cid) == g
    index, entries, _ = ui.build_index(c, public_yamls=(y,))
    assert index.read_text(encoding="utf-8").count("<img") == 1  # only the public run's thumbnail
    for e in entries:
        if e.campaign in ("viva_20990101-000001", "viva_20990102-000003", "main_v1"):
            assert e.section != "public" and e.view.gallery is None
            assert "<img" not in (e.run_dir / "demo.html").read_text(encoding="utf-8"), e.run_dir


def test_fake_llm_run_with_real_public_training_stays_in_the_public_section(campaigns):
    c, y = campaigns
    sha = ui.data_fingerprint(y, ("train", "val"))["sha256"]
    campaign_run(c, "viva_20990101-000002", data={"sha256": sha}, llm_model="fake")
    entries = {e.campaign: e for e in ui.load_index(c, public_yamls=(y,))}
    e = entries["viva_20990101-000002"]
    assert ui.llm_kind(e.view) == "fake" and e.section == "public"  # real scores and masks: not 'synthetic'
    page = ui.render_index(list(entries.values()), c)
    public = page.split('id="public"')[1].split('id="synthetic"')[0]
    assert "scripted stand-in (--fake-llm), not intelligent" in _row(public, "viva_20990101-000002")
    assert "viva_20990101-000002" not in page.split('id="synthetic"')[1]


def test_run_pages_link_back_to_the_index(campaigns, tmp_path):
    c, y = campaigns
    lone = make_run(tmp_path / "elsewhere")
    assert "back to all runs" not in ui.render_page(ui.load_run(lone, public_yamls=()))  # no index there
    ui.build_index(c, public_yamls=(y,))
    for run in (c / "main_v1" / "random" / "r1", c / "viva_20990102-000003" / "llm_reflection" / "r0"):
        page = (run / "demo.html").read_text(encoding="utf-8")
        assert '<div class="backnav"><a href="../../../index.html">← back to all runs</a></div>' in page
    later = campaign_run(c, "viva_20990104-000000", trainer="mock")  # e.g. a 'quick' run after the index
    page = ui.render_run(later, public_yamls=(y,)).read_text(encoding="utf-8")
    assert 'href="../../../index.html"' in page
    (c / "index.html").write_text("<html>someone else's index</html>")  # not ours: no link
    assert "back to all runs" not in ui.render_page(ui.load_run(later, public_yamls=()))


def test_non_llm_runs_render_without_decision_cards(campaigns):
    c, y = campaigns
    ui.build_index(c, public_yamls=(y,))
    rand = (c / "main_v1" / "random" / "r0" / "demo.html").read_text(encoding="utf-8")
    ref = (c / "main_v1" / "ref_defaults" / "r0" / "demo.html").read_text(encoding="utf-8")
    llm = (c / "main_v1" / "llm_reflection" / "r0" / "demo.html").read_text(encoding="utf-8")
    assert 'plabel">Decision' in llm and 'plabel">Reflection' in llm  # the agent's page is unchanged
    for page in (rand, ref):
        for noise in (
            'plabel">Decision',
            'plabel">Reflection',
            "no transcript of the LLM calls",
            "LLM unknown",
            "LLM calls",
            ">predicted<",
            "hypothesis supported",
            "agent predicted",
            "no lesson recorded",
            'class="actions"',
        ):
            assert noise not in page, noise
        assert 'plabel">Proposed by' in page and "LLM</b> none (this method does not use an LLM)" in page
        assert '<b>score</b><span><span class="score">0.3500</span> val mask mAP50-95' in page
    assert "drawn at random" in rand and "The trials, one by one" in rand and "of 900 budget" in rand
    assert '<svg class="progress"' in rand and "stop reason: budget used up" in rand
    assert "fixed configuration, outside the search budget" in ref and "Reference run:" in ref
    assert '<svg class="progress"' not in ref and "GPU budget" not in ref and "s left" not in ref
    assert "the agent decided to stop" not in ref and "search space</b> no search" in ref
    assert "BEST (selected)" in rand and "BEST (selected)" not in ref  # one fixed trial is not a selection
    assert "★" in rand and 'class="bestrow"' in rand and "★" not in ref and 'class="bestrow"' not in ref
    assert 'plabel">Proposed by</div><div>a random draw from the search space' in rand
    assert "no LLM, no reasoning" not in rand  # said once in the intro, not in every card


def test_tpe_cards_name_the_start_up_draws(tmp_path):
    run = campaign_run(tmp_path / "campaigns", "main_v1", "tpe", 0)
    rows = []
    for i in range(5):
        rec = json.loads(record(i, 0.3 + i / 100).model_dump_json())
        rec.update(method="tpe", trial_id=f"tpe-r0-t{i:02d}", plan=None, reflection=None)
        if i == 1:  # failed: Optuna is told FAIL, so it does not count towards the start-up draws
            rec["result"].update(status="failed_oom", val_mask_map50_95=None, val_mask_map50=None)
        rows.append(rec)
    (run / "trials.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    labels = ui.tpe_labels(ui.load_run(run, public_yamls=()).records, 3)
    assert labels == {
        0: "random start-up draw (1 of 3)",
        1: "random start-up draw (2 of 3)",
        2: "random start-up draw (3 of 3)",
        3: "random start-up draw (one more: a failed trial does not count towards the 3)",
        4: "TPE model, built on the earlier scores",
    }
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert 'plabel">Proposed by</div><div>random start-up draw (1 of 3)</div>' in page
    assert 'plabel">Proposed by</div><div>TPE model, built on the earlier scores</div>' in page
    assert "Proposed by</div><div>proposed by" not in page and page.count("Optuna&#x27;s TPE sampler") == 1
    assert "its first 3 scored trials are random start-up draws" in page  # the intro, once
    manifest = json.loads((run / "manifest.json").read_text())
    (run / "manifest.json").write_text(json.dumps({**manifest, "tpe": {"n_startup_trials": 1}}))
    page = ui.render_page(ui.load_run(run, public_yamls=()))
    assert "random start-up draw (1 of 1)" in page and "its first 1 scored trials" in page


def test_malformed_runs_do_not_stop_the_index(campaigns, monkeypatch, capsys):
    c, y = campaigns
    odd = c / "main_v1" / "llm_reflection" / "r0"  # 'llm' a string, 'space_dimensions' a list
    manifest = json.loads((odd / "manifest.json").read_text())
    (odd / "manifest.json").write_text(json.dumps({**manifest, "llm": "qwen", "space_dimensions": ["x"]}))
    rand = c / "main_v1" / "random" / "r1"  # a trial whose config, plan and budget are strings
    rec = json.loads((rand / "trials.jsonl").read_text())
    rec.update(config="<b>odd</b>", plan="p", budget="b")
    (rand / "trials.jsonl").write_text(json.dumps(rec) + "\n")
    unreadable = {c / "main_v1" / "ref_defaults" / "r1", c / "viva_20990101-000001" / "llm_reflection" / "r0"}
    no_page = c / "viva_20990102-000004" / "llm_reflection" / "r0"
    load_run, render_page = ui.load_run, ui.render_page

    def fake_load(run_dir, **kw):
        if run_dir in unreadable:
            raise RuntimeError(f"secret detail {run_dir}")  # the message must not reach the page
        return load_run(run_dir, **kw)

    def fake_render(view, **kw):
        if view.run_dir == no_page:
            raise ValueError("secret detail")
        return render_page(view, **kw)

    monkeypatch.setattr(ui, "load_run", fake_load)
    monkeypatch.setattr(ui, "render_page", fake_render)
    assert ui.main(["index", "--campaigns", str(c), "--data", str(y), "--no-open"]) == 0
    assert "could not be read or rendered (listed without a link): 3" in capsys.readouterr().out
    page = (c / "index.html").read_text(encoding="utf-8")
    assert "secret detail" not in page and str(c) not in page
    main = page.split('id="main"')[1].split('id="overnight"')[0]
    assert _cells(_row(main, "could not be read (RuntimeError)")) == [
        *("r1", "could not be read (RuntimeError)", "-")
    ]
    assert (
        "main_v1/ref_defaults/r1/demo.html" not in page
        and not (c / "main_v1/ref_defaults/r1/demo.html").exists()
    )
    assert _cells(_row(main, 'href="main_v1/llm_reflection/r0/demo.html"'))[1:4] == ["r0", "1", "300"]
    assert "llm_reflection/r0/demo.html" in main and (odd / "demo.html").is_file()
    assert "&lt;b&gt;odd&lt;/b&gt;" in (rand / "demo.html").read_text(encoding="utf-8")
    synthetic = page.split('id="synthetic"')[1].split('id="live"')[0]
    assert "page could not be rendered (ValueError)" in _row(synthetic, "viva_20990102-000004")
    assert "viva_20990102-000004/llm_reflection" not in page and not (no_page / "demo.html").exists()
    assert "Viva runs that could not be read" in synthetic
    assert "could not be read (RuntimeError)" in _row(synthetic, "viva_20990101-000001")
    assert "viva_20990101-000001" not in page.split('id="public"')[1].split('id="synthetic"')[0]


def test_index_leaves_the_live_page_of_a_running_run_alone(campaigns):
    c, y = campaigns
    running = campaign_run(
        c, "viva_20990105-000000", trainer="mock", finished=False, started="2099-01-05T00:00:00+00:00"
    )
    (running / "demo.html").write_text("LIVE PAGE OF ANOTHER PROCESS", encoding="utf-8")
    index, entries, written = ui.build_index(c, public_yamls=(y,))
    assert (running / "demo.html").read_text(encoding="utf-8") == "LIVE PAGE OF ANOTHER PROCESS"
    assert written == len(entries) - 1
    assert "running now" in _row(index.read_text(encoding="utf-8"), "viva_20990105-000000")


def test_cmd_index_prints_the_counts(campaigns, capsys):
    c, y = campaigns
    assert ui.main(["index", "--campaigns", str(c), "--data", str(y), "--no-open"]) == 0
    out = capsys.readouterr().out
    assert (
        "main_v1: 6 runs | overnight: 2 | public BBBC038: 1 (1 with masks) | synthetic: 8 (6 listed)" in out
    )
    assert "run pages written: 18" in out and str(Path.home()) not in out
    assert ui.main(["index", "--campaigns", str(c / "nowhere"), "--no-open"]) == 1


def test_cmd_index_says_so_when_no_browser_opens(campaigns, capsys, monkeypatch):
    c, y = campaigns
    opened: list[str] = []
    monkeypatch.setattr(ui.webbrowser, "open", lambda uri: opened.append(uri) or False)
    assert ui.main(["index", "--campaigns", str(c), "--data", str(y)]) == 3  # the launcher then exits 1
    assert len(opened) == 1 and "by hand" in capsys.readouterr().err
    monkeypatch.setattr(ui.webbrowser, "open", lambda uri: True)
    assert ui.main(["index", "--campaigns", str(c), "--data", str(y)]) == 0


def test_live_commands_for_windows_and_for_a_repository_outside_home(monkeypatch, tmp_path):
    rel = ui.ROOT.relative_to(Path.home())
    posix = ui._live_box(windows=False)
    assert f"cd ~/{rel.as_posix()} &amp;&amp; .venv/bin/python scripts/demo_ui.py quick</code>" in posix
    assert "Demo_Arayuzu.command" in posix and "/path/to/" not in posix
    win = ui._live_box(windows=True)
    folder = str(rel).replace("/", "\\")
    assert (
        f"cd /d &quot;%USERPROFILE%\\{folder}&quot; &amp;&amp; .venv\\Scripts\\python scripts\\demo_ui.py "
        "real --budget 300</code>"
    ) in win
    assert "~/" not in win and ".venv/bin" not in win and "Command Prompt" in win
    monkeypatch.setattr(ui, "ROOT", tmp_path / "cilia-agent")  # not under the home folder
    # four commands, each in the code and in the copy button, plus the note that names the placeholder
    for windows, where in ((False, "/path/to/cilia-agent"), (True, "C:\\path\\to\\cilia-agent")):
        box = ui._live_box(windows=windows)
        assert box.count(where) == 9 and "&lt;repo&gt;" not in box and str(tmp_path) not in box
        assert "Replace <code>" in box
