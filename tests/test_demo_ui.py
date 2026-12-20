"""Synthetic tests for scripts/demo_ui.py (the viva demo page). No real runs, no LLM, no training.

Small fixture runs are written to tmp_path in the same format as campaign.run_one writes them (TrialRecord
lines in trials.jsonl, searcher transcript lines in llm_transcript.jsonl, manifest.json, search_result.json).
"""

from __future__ import annotations

import json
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
    assert g.joinpath("index.html").resolve().as_uri() in page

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
