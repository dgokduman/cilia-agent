#!/usr/bin/env python
"""A simple, readable demo page for the viva: one agent search rendered as ONE static, offline HTML file.

    python scripts/demo_ui.py show campaigns/viva_20261220-034510 [--gallery DIR] [--no-open]
    python scripts/demo_ui.py quick [--fake-llm] [--budget S] [--no-open]     # MockTrainer, SYNTHETIC scores
    python scripts/demo_ui.py real [--data YAML] [--budget S] [--device D] [--no-open]   # public BBBC038
    python scripts/demo_ui.py index [--no-open]        # every run's page + campaigns/index.html (all runs)

``show`` renders an existing run (``campaigns/viva_X`` or its ``llm_reflection/r0`` folder); if the run is still
being written it keeps re-rendering until it ends. ``quick`` starts ``scripts/viva_demo.py`` (MockTrainer,
real local LLM unless --fake-llm) and re-renders the page every 2 s while it runs; its terminal output stays
visible. ``real`` is the cross-platform (no bash) version of ``scripts/demo_bbbc038.sh``: a short REAL training
search on public data, then ``scripts/visualize_predictions.py`` draws the best checkpoint's masks into
``~/cilia_private/visualizations/bbbc038_demo``, which is copied to ``bbbc038_demo_<campaign_id>`` (the next
'real' run overwrites the shared folder) and embedded in the page. ``show`` finds that per-run copy by itself.

The page is written to ``<run_dir>/demo.html`` (campaigns/ is git-ignored) and opened in the default browser
(file:// URI; no server, no port, no CDN). While the run is in progress the page reloads itself every 3 s.
``index`` (re)renders the page of every run under campaigns/ (main_v1, overnight_exploratory_v1, viva_*; not
_pilot) and writes ``campaigns/index.html``, one clickable overview with relative links; once it exists, every
run page links back to it. Runs without an LLM (random, TPE, the fixed references) get the same page without
the decision / reflection parts.

Privacy: images are embedded only for public data (BBBC038 / coco8), checked three ways (the run's data
fingerprint, the gallery folder name and the gallery's own manifest); for any other data the page says only
that the mask gallery is private. All text from files and LLM replies is HTML-escaped; home paths are
replaced by ``~``. A public gallery is linked by a relative path (a file:// link only if there is none, e.g. on
another drive). One malformed run folder does not stop ``index``: its row says it could not be read.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import quote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from cilia_agent.agent.prompts import TOOL_RESULT_PREFIX  # noqa: E402
from cilia_agent.core.types import REFERENCE_METHODS, SEARCH_METHODS  # noqa: E402
from cilia_agent.data.fingerprint import (  # noqa: E402
    DataFingerprintError,
    data_fingerprint,
    dataset_root,
)

VIVA_DEMO = ROOT / "scripts" / "viva_demo.py"
VISUALIZE = ROOT / "scripts" / "visualize_predictions.py"
CAMPAIGNS = ROOT / "campaigns"
PAGE_NAME = "demo.html"
DEFAULT_PUBLIC_DATA = Path.home() / "datasets" / "bbbc038" / "yolo_v1" / "data.yaml"
DEFAULT_GALLERY = Path.home() / "cilia_private" / "visualizations" / "bbbc038_demo"
PUBLIC_MARKERS = ("bbbc038", "coco8")
PUBLIC_NAMES = {
    "bbbc038": "BBBC038v1 (Broad Bioimage Benchmark, cell nuclei)",
    "coco8": "coco8-seg (Ultralytics sample, 4 COCO images)",
}
FAILURE_RESULT = (
    "search_result.server_failure.json"  # campaign.run_one's name for it after an LLM server failure
)
RENDER_EVERY_S = 2.0
RELOAD_EVERY_MS = 3000
INACTIVE_AFTER_S = 600  # `show` stops watching an unfinished run after 10 min without any file change
RESULT_GRACE_S = 30  # search_result.json without a finished manifest: run_one is still writing the transcript
MAX_EMBED_BYTES = 8_000_000
ACTIONS = ("check_config", "get_trial_curve", "run_trial", "stop")
SCORED = ("completed", "truncated")
STATUS_WORDS = {
    "completed": "completed",
    "truncated": "stopped early at the budget limit (still scored)",
    "failed_oom": "failed: out of GPU memory",
    "failed_error": "failed: error in training",
    "timeout": "failed: hard time-out",
}
STOP_WORDS = {
    "budget_exhausted": "budget used up (less than one minimum trial left)",
    "searcher_stop": "the agent decided to stop",
    "proposal_failures": "three failed decisions in a row",
    "rejection_limit": "too many rejected proposals",
}
FAIL_WORDS = {  # ProposalFailed reasons of agent/llm_searcher.py
    "max_repairs": "still invalid after the allowed repairs",
    "max_turns": "no run_trial within the allowed LLM calls",
}
STOP_SHORT = {  # the same, for the index tables
    "budget_exhausted": "budget used up",
    "searcher_stop": "agent stopped",
    "proposal_failures": "3 failed decisions",
    "rejection_limit": "too many rejections",
}
REFERENCE_TEXT = "fixed configuration, outside the search budget"
METHOD_WORDS = {
    "llm_reflection": "LLM agent with reflection",
    "llm_no_reflection": "LLM agent without reflection (ablation)",
    "random": "random search (baseline, no LLM)",
    "tpe": "TPE, Bayesian optimisation with Optuna (baseline, no LLM)",
    "ref_defaults": "reference: Ultralytics default settings (fixed, no search)",
    "ref_manual": "reference: the previous study's manual settings (fixed, no search)",
}
METHOD_SHORT = {  # the paper's labels (eval/aggregate.py METHOD_LABELS)
    "llm_reflection": "LLM + reflection",
    "llm_no_reflection": "LLM, no reflection",
    "random": "Random",
    "tpe": "TPE",
    "ref_defaults": "Ref. defaults",
    "ref_manual": "Ref. manual",
}
NON_LLM_METHODS = ("random", "tpe", *REFERENCE_METHODS)
TPE_STARTUP_DEFAULT = 3  # configs/campaign.yaml tpe.n_startup_trials (a manifest keeps only its hash)
PROPOSED_BY = {  # the per-trial "Proposed by" line of the methods without an LLM (tpe: see tpe_labels)
    "random": "a random draw from the search space (uniform, no repeats)",
    "ref_defaults": f"{REFERENCE_TEXT} (configs/references.yaml)",
    "ref_manual": f"{REFERENCE_TEXT} (configs/references.yaml)",
}
METHOD_HOW = {  # the same once, above the trial cards ({n}: the number of TPE start-up draws)
    "random": "drawn at random (uniformly, no repeats) from the search space",
    "tpe": (
        "proposed by Optuna's TPE sampler: its first {n} scored trials are random start-up draws, the later "
        "ones are chosen by a model built on the earlier scores"
    ),
}
MODEL_WORDS = {"n": "nano", "s": "small", "m": "medium", "l": "large", "x": "extra large"}
_IMAGE_ID = re.compile(r"\bg[0-9A-Za-z]{4,}_f[0-9A-Za-z]{2,}\b")  # cilia frame-stem pattern (never shown)


class NotPublicData(ValueError):
    """The data path does not look like a public dataset. The message never contains the path."""


# --- small helpers -----------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Rows of a JSONL file and the number of skipped lines (a file being appended may end mid-line)."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return rows, 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            skipped += 1
    return rows, skipped


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def scrub(text: Any) -> str:
    """Display text without home or repository paths and without image-stem-like ids."""
    s = "" if text is None else str(text)
    for root, label in ((str(ROOT), "<repo>"), (str(Path.home()), "~")):
        s = s.replace(root, label)
        s = s.replace(root.replace("\\", "/"), label)
    return _IMAGE_ID.sub("[image id]", s)


def esc(text: Any) -> str:
    return html.escape(scrub(text), quote=True)


def _dict(x: Any) -> dict[str, Any]:
    """``x`` if it is a dict, else an empty one (a malformed file must not crash a page)."""
    return x if isinstance(x, dict) else {}


def _list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else []


def num(x: Any) -> float | None:
    """A number read from a file, or None (strings, bools and missing values are not numbers here)."""
    return float(x) if isinstance(x, int | float) and not isinstance(x, bool) else None


def index_of(rec: dict[str, Any]) -> int:
    """trial_index of a record as an int (-1 if missing or not an int)."""
    ti = rec.get("trial_index")
    return ti if isinstance(ti, int) and not isinstance(ti, bool) else -1


def fnum(x: Any, nd: int = 3) -> str:
    return "-" if not isinstance(x, int | float) or isinstance(x, bool) else f"{x:.{nd}f}"


def fint(x: Any) -> str:
    return "-" if not isinstance(x, int | float) or isinstance(x, bool) else f"{x:,.0f}"


def tid(index: Any) -> str:
    return f"t{int(index):02d}" if isinstance(index, int) else "t??"


def rel_to_repo(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.name


def cfg_fields(cfg: dict[str, Any] | str | None) -> dict[str, str]:
    """The five knobs as display strings, from a config dict or from TrialConfig.short() text."""
    if isinstance(cfg, dict):
        model = str(cfg.get("model", "?")).replace("-seg", "")
        size = model[len("yolov8") :] if model.startswith("yolov8") else model.replace("yolo", "")
        lr = cfg.get("lr0")
        return {
            "model": size,
            "image size": str(cfg.get("imgsz", "?")),
            "epochs": str(cfg.get("epochs", "?")),
            "lr0": f"{lr:g}" if isinstance(lr, int | float) else str(lr),
            "augmentation": str(cfg.get("augmentation_profile", "?")),
        }
    if isinstance(cfg, str) and cfg.count("/") == 4:
        size, imgsz, ep, lr, aug = cfg.split("/")
        return {
            "model": size,
            "image size": imgsz,
            "epochs": ep.removesuffix("ep"),
            "lr0": lr.removeprefix("lr"),
            "augmentation": aug,
        }
    return {}


def cfg_short(cfg: dict[str, Any] | str | None) -> str:
    f = cfg_fields(cfg)
    if not f:
        return "" if cfg is None else str(cfg)
    return f"{f['model']}/{f['image size']}/{f['epochs']}ep/lr{f['lr0']}/{f['augmentation']}"


def cfg_words(cfg: dict[str, Any] | str | None) -> str:
    f = cfg_fields(cfg)
    if not f:
        return "unknown configuration"
    size = f["model"]
    word = MODEL_WORDS.get(size[-1:], "")
    model = f"YOLOv8-{size}" if size in MODEL_WORDS else f"YOLO {size}"
    return (
        f"{model}{f' ({word})' if word else ''}, image size {f['image size']} px, {f['epochs']} epochs, "
        f"learning rate lr0 {f['lr0']}, {f['augmentation']} augmentation"
    )


def cfg_changes(old: dict[str, Any] | str | None, new: dict[str, Any] | str | None) -> list[str]:
    a, b = cfg_fields(old), cfg_fields(new)
    if not a or not b:
        return []
    return [f"{k} {a[k]} → {b[k]}" for k in a if a[k] != b.get(k)]


# --- parsed agent steps ------------------------------------------------------------------------------------
@dataclass
class Step:
    """One LLM call of a decision: the action the agent chose and what came back."""

    action: str  # check_config | get_trial_curve | run_trial | stop | invalid | llm_error
    reasoning: str = ""
    config: dict[str, Any] | str | None = None
    curve_of: str | None = None  # get_trial_curve: the trial asked for
    result: str = ""  # the tool result in plain words
    tone: str = "info"  # good | bad | info (colour of the result line)
    repair: bool = False  # this reply corrects a rejected one
    rejected: list[str] = field(default_factory=list)  # why this reply was not accepted
    changes: list[str] = field(default_factory=list)  # config changes against the previous step
    note: str = ""
    seconds: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class Decision:
    trial_index: int
    steps: list[Step] = field(default_factory=list)
    runner_rejected: list[str] = field(default_factory=list)  # the previous proposal, rejected by the runner
    # the decision ended without a proposal (ProposalFailed: max_repairs / max_turns / llm_error: ...)
    failed: bool = False
    fail_reason: str | None = None  # None = failed, reason unknown (no events.jsonl entry for it)
    fail_errors: list[str] = field(default_factory=list)  # why the last reply was not accepted
    last_attempt: bool = False  # no decision for this trial followed (the search ended after it)


@dataclass
class Reflection:
    trial_index: int
    lesson: str | None = None
    supported: str | None = None
    error: str | None = None
    seconds: float | None = None


def _usage(step: Step, usage: Any) -> None:
    if isinstance(usage, dict):
        step.seconds = usage.get("wall_seconds")
        step.prompt_tokens = usage.get("prompt_tokens")
        step.output_tokens = usage.get("output_tokens")


def _load_obj(text: Any) -> dict[str, Any] | None:
    try:
        obj = json.loads(text) if isinstance(text, str) else None
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _not_fit_sum(est: Any, reserve: Any, remaining: Any) -> str:
    """Why a config does not fit, as the sum check_config tests: estimate + soft-stop reserve > remaining."""
    e, r, left = num(est), num(reserve), num(remaining)
    if e is None or left is None:
        return f"more than the remaining {fint(remaining)} s"
    r = r or 0.0
    nd = 0 if round(e + r) > round(left) else 1  # whole seconds unless rounding would hide the difference
    return f"~{e:.{nd}f} + {r:.{nd}f} s reserve = {e + r:.{nd}f} s > {left:.{nd}f} s remaining"


def _seconds_text(text: str) -> str:
    """'475.0' -> '475' (console numbers); anything else unchanged."""
    try:
        return f"{float(text):.0f}"
    except ValueError:
        return text


def describe_tool(name: str, result: Any) -> tuple[str, str]:
    """A tool result in plain words and its tone."""
    if not isinstance(result, dict):
        return f"{name}: result could not be read", "info"
    if name == "check_config":
        est, reserve = result.get("estimated_gpu_seconds"), result.get("soft_stop_reserve_seconds")
        remaining, fits = result.get("remaining_gpu_seconds"), result.get("fits_remaining_budget")
        if not result.get("valid"):
            if result.get("duplicate_of"):
                dup = result["duplicate_of"]
                return f"NOT valid: same configuration as {dup} (already trained; would be rejected)", "bad"
            errors = "; ".join(str(e) for e in result.get("errors") or []) or "invalid configuration"
            return f"NOT valid: {errors}", "bad"
        cost = f"~{fint(est)} GPU-s" + (f" (+{fint(reserve)} s reserve)" if num(reserve) is not None else "")
        if fits is True:
            return f"valid, {cost}, fits the remaining {fint(remaining)} s", "good"
        if fits is False:
            return f"valid, but does NOT fit: {_not_fit_sum(est, reserve, remaining)}", "bad"
        return "valid (no cost estimate available)", "info"
    if name == "get_trial_curve":
        pts = [p for p in result.get("points") or [] if isinstance(p, dict)]
        vals = [(p.get("epoch"), p.get("val_mask_map50_95")) for p in pts]
        vals = [(e, v) for e, v in vals if isinstance(v, int | float)]
        who = result.get("trial_id", "?")
        if not vals:
            return f"learning curve of {who}: no scored epochs", "info"
        best = max(vals, key=lambda ev: ev[1])
        return (
            f"learning curve of {who}: {len(vals)} epochs, mAP50-95 {fnum(vals[0][1])} → {fnum(vals[-1][1])} "
            f"(best {fnum(best[1])} at epoch {best[0]})",
            "info",
        )
    return f"{name}: done", "info"


def _apply_outcome(step: Step, message: str) -> bool:
    """Read the message that answered ``step`` (the next call's last message). True = a repair request."""
    first = message.split("\n", 1)[0]
    if first.startswith(TOOL_RESULT_PREFIX + " "):
        name, _, payload = first[len(TOOL_RESULT_PREFIX) + 1 :].partition(": ")
        try:
            result = json.loads(payload)
        except json.JSONDecodeError:
            result = None
        step.result, step.tone = describe_tool(name, result)
        return False
    if first.startswith("ERROR"):
        errors = [ln[2:] for ln in message.splitlines()[1:] if ln.startswith("- ")]
        step.rejected = errors or [first]
        return True
    if first.startswith("Before this run_trial"):
        step.note = "held back once: the agent is asked to read a learning curve before training"
        return False
    step.note = first[:200]
    return False


def _runner_rejections(state: str) -> list[str]:
    marker = "Your previous proposal was rejected by the runner:"
    if marker not in state:
        return []
    tail = state.split(marker, 1)[1]
    out = []
    for ln in tail.splitlines()[1:]:
        if not ln.startswith("- "):
            break
        out.append(ln[2:])
    return out


def _step_from_reply(entry: dict[str, Any]) -> Step:
    if entry.get("error"):
        step = Step("llm_error", note=f"LLM call failed: {entry['error']}")
        _usage(step, entry.get("usage"))
        return step
    data = _load_obj(entry.get("response_content"))
    if data is None:
        step = Step("invalid", note="the reply was not a JSON object")
        _usage(step, entry.get("usage"))
        return step
    action = data.get("action")
    step = Step(action if action in ACTIONS else "invalid", reasoning=str(data.get("reasoning") or ""))
    if action not in ACTIONS:
        step.note = f"unknown action {action!r}"
    if isinstance(data.get("config"), dict) and action in ("check_config", "run_trial"):
        step.config = data["config"]
    if action == "get_trial_curve":
        step.curve_of = str(data.get("trial_id"))
    _usage(step, entry.get("usage"))
    return step


def _mark_changes(decisions: Iterable[Decision]) -> None:
    for d in decisions:
        prev: dict[str, Any] | str | None = None
        for s in d.steps:
            if s.config is None:
                continue
            if prev is not None:
                s.changes = cfg_changes(prev, s.config)
            prev = s.config


def parse_transcript(entries: Sequence[dict[str, Any]]) -> tuple[list[Decision], dict[int, Reflection]]:
    """llm_transcript.jsonl -> decisions (each LLM call a Step) and reflections by trial index.

    The tool result of a call is the NEXT call's last message (TOOL_RESULT ...), as is a repair request
    (ERROR ...) or the curve nudge; the last call of a decision (run_trial / stop) has no answer."""
    decisions: list[Decision] = []
    reflections: dict[int, Reflection] = {}
    current: Decision | None = None
    for e in entries:
        ti = e.get("trial_index")
        ti = ti if isinstance(ti, int) else -1
        last = e.get("last_message") or ""
        if e.get("kind") == "reflection":
            data = _load_obj(e.get("response_content")) or {}
            usage = e.get("usage") if isinstance(e.get("usage"), dict) else {}
            reflections[ti] = Reflection(
                ti,
                lesson=data.get("lesson"),
                supported=data.get("hypothesis_supported"),
                error=e.get("error"),
                seconds=usage.get("wall_seconds"),
            )
            continue
        repair = False
        if last.startswith("DECISION") or current is None or current.trial_index != ti:
            current = Decision(ti, runner_rejected=_runner_rejections(last))
            decisions.append(current)
        elif current.steps:
            repair = _apply_outcome(current.steps[-1], last)
        step = _step_from_reply(e)
        step.repair = repair
        current.steps.append(step)
    _mark_changes(decisions)
    return decisions, reflections


# Lines printed by scripts/viva_demo.py (Narrator / print_trial): the live source while the run is going,
# because the searcher writes llm_transcript.jsonl only when the search ends.
_C_DECISION = re.compile(r"^DECISION for the next trial \(t(\d+)\)")
_C_LLM = re.compile(r"^\s+LLM\s+([\d.]+) s -> (\S+)\s*(.*)$")
_C_REFL = re.compile(r"^\s+LLM\s+([\d.]+) s -> reflection \(hypothesis supported: (\w+)\)")
_C_REASON = re.compile(r"^\s+reasoning: (.*)$")
_C_CHECK = re.compile(r"^\s+tool check_config: valid=(\w+), ~(\S+) GPU s, (.+?) the remaining (\S+) s")
_C_TOOL = re.compile(r"^\s+tool (\w+): (\d+) curve points")
_C_REPAIR = re.compile(r"^\s+repair requested: (.*)$")
_C_OTHER = re.compile(
    r"^(\s+== trial |\s+(hypothesis|expected|result|lesson):\s|method |trainer |LLM: |selected |files: |ERROR|Traceback)"
)


def parse_console(lines: Sequence[str]) -> tuple[list[Decision], dict[int, Reflection]]:
    decisions: list[Decision] = []
    reflections: dict[int, Reflection] = {}
    current: Decision | None = None
    pending_repair = False
    in_reasoning = False
    for raw in lines:
        line = raw.rstrip("\r\n")
        if m := _C_DECISION.match(line):
            current = Decision(int(m.group(1)))
            decisions.append(current)
            pending_repair = in_reasoning = False
            continue
        if current is None:
            continue
        if m := _C_REFL.match(line):
            reflections[current.trial_index] = Reflection(
                current.trial_index, supported=m.group(2), seconds=float(m.group(1))
            )
            in_reasoning = False
        elif m := _C_LLM.match(line):
            action = m.group(2)
            step = Step(action if action in ACTIONS else "invalid", seconds=float(m.group(1)))
            if action in ("check_config", "run_trial") and m.group(3):
                step.config = m.group(3).strip()
            step.repair, pending_repair = pending_repair, False
            current.steps.append(step)
            in_reasoning = False
        elif (m := _C_REASON.match(line)) and current.steps:
            current.steps[-1].reasoning = m.group(1)
            in_reasoning = True
        elif (m := _C_CHECK.match(line)) and current.steps:
            valid, est, fits, remaining = m.groups()
            est, remaining = _seconds_text(est), _seconds_text(remaining)
            s = current.steps[-1]
            if valid != "True":
                s.result, s.tone = "NOT valid (duplicate or outside the search space)", "bad"
            elif fits == "fits":
                s.result, s.tone = f"valid, ~{est} GPU-s, fits the remaining {remaining} s", "good"
            elif (
                fits == "does NOT fit"
            ):  # the console line has no reserve: name it rather than compare numbers
                s.result = (
                    f"valid, but does NOT fit the remaining {remaining} s "
                    f"(estimate ~{est} s plus the end-of-run reserve)"
                )
                s.tone = "bad"
            else:
                s.result, s.tone = f"valid, ~{est} GPU-s", "info"
            in_reasoning = False
        elif (m := _C_TOOL.match(line)) and current.steps:
            current.steps[-1].result = f"read the learning curve ({m.group(2)} epochs)"
            in_reasoning = False
        elif (m := _C_REPAIR.match(line)) and current.steps:
            current.steps[-1].rejected = [m.group(1).removeprefix("- ")]
            pending_repair, in_reasoning = True, False
        elif _C_OTHER.match(line) or not line.strip():
            in_reasoning = False
        elif in_reasoning and current.steps:  # a reasoning text with line breaks
            current.steps[-1].reasoning += " " + line.strip()
    _mark_changes(decisions)
    return decisions, reflections


OUTCOME_EVENTS = ("proposal_failed", "rejected")


def mark_outcomes(
    decisions: Sequence[Decision],
    events: Sequence[dict[str, Any]],
    *,
    trial_indices: Iterable[int],
    search_over: bool,
) -> None:
    """Mark the decisions that ended without a trial (no GPU charged).

    A decision followed by another one for the same trial either failed (ProposalFailed; events.jsonl
    'proposal_failed' with reason max_repairs / max_turns / llm_error: ...) or its proposal was rejected by the
    runner (events.jsonl 'rejected'; the next state message names the errors). So did the last decision of an
    ended search if it neither trained (no trial record) nor stopped. core.runner appends exactly one of these
    two events per such decision, in the same order, so the n-th event belongs to the n-th such decision."""
    outcomes = [e for e in events if e.get("event") in OUTCOME_EVENTS]
    trained = set(trial_indices)
    k = 0
    for i, d in enumerate(decisions):
        nxt = decisions[i + 1] if i + 1 < len(decisions) else None
        if nxt is not None and nxt.trial_index != d.trial_index:
            continue
        if nxt is None:
            stopped = bool(d.steps) and d.steps[-1].action == "stop"
            if not search_over or d.trial_index in trained or stopped:
                continue
            d.last_attempt = True
        event = outcomes[k] if k < len(outcomes) else None
        k += 1
        if event is None:  # no events.jsonl entry: a runner rejection shows up in the next state message
            last = d.steps[-1] if d.steps else None
            by_runner = bool(nxt is not None and nxt.runner_rejected and last and last.action == "run_trial")
            d.failed = not by_runner
            continue
        if event.get("event") == "rejected":  # the runner rejected the proposal
            raw = event.get("errors")
            errors = [str(x) for x in raw] if isinstance(raw, list) else ([str(raw)] if raw else [])
            if nxt is not None:
                nxt.runner_rejected = nxt.runner_rejected or errors  # the console shows no state text
            else:
                d.failed, d.fail_reason, d.fail_errors = True, "rejected by the runner", errors
            continue
        d.failed = True
        d.fail_reason = str(event.get("reason") or "") or None
        rejected = event.get("rejected")
        if d.fail_reason == "max_repairs" and isinstance(rejected, list) and rejected:
            last_reply = rejected[-1] if isinstance(rejected[-1], dict) else {}
            errs = last_reply.get("errors")
            d.fail_errors = [str(x) for x in errs] if isinstance(errs, list) else []


# --- public data checks ------------------------------------------------------------------------------------
def public_data_name(data: str | Path) -> str:
    """'bbbc038' or 'coco8' for a public dataset; raises NotPublicData otherwise (message names no path).

    The path must contain 'bbbc038' or 'coco8' (symlinks resolved). For an existing yaml, its dataset root and
    every image location it names (each train/val/test entry, and each line of a txt image list) must contain
    that same marker, and none of them, nor the class names, may mention cilia."""
    p = Path(data).expanduser()
    text = _norm(p)
    hits = [m for m in PUBLIC_MARKERS if m in text]
    if len(hits) != 1 or "cilia" in text:
        raise NotPublicData(
            "the data path does not look like a public dataset (it must contain 'bbbc038' or 'coco8'); "
            "this UI is for privacy-safe demos only"
        )
    marker = hits[0]
    if p.is_file():
        try:
            import yaml

            cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception as e:  # unreadable yaml: refuse rather than guess
            raise NotPublicData("the data yaml could not be read") from e
        if not isinstance(cfg, dict):
            raise NotPublicData("the data yaml is not a mapping; refused")
        refused = NotPublicData("the data yaml points to data that does not look public; refused")
        inner = json.dumps({k: cfg.get(k) for k in ("path", "train", "val", "test", "names")}, default=str)
        inner = inner.lower()
        for repo in (ROOT.as_posix(), json.dumps(str(ROOT))[1:-1]):  # the repo folder is named cilia-agent
            inner = inner.replace(repo.lower(), "")
        if "cilia" in inner:
            raise refused
        root = dataset_root(p, cfg)
        for place in [root, *_image_places(root, cfg)]:
            where = _norm(place)
            if marker not in where or "cilia" in where:
                raise refused
    return marker


def _image_places(root: Path, cfg: dict[str, Any]) -> list[Path]:
    """Every location the yaml's splits name, resolved as data.fingerprint/Ultralytics do: each entry (relative
    = relative to the dataset root) and, for a txt image list, each listed image."""
    places: list[Path] = []
    for split in ("train", "val", "test"):
        spec = cfg.get(split)
        if not spec:
            continue
        for item in spec if isinstance(spec, list) else [spec]:
            entry = Path(str(item)).expanduser()
            entry = entry if entry.is_absolute() else root / entry
            places.append(entry)
            if entry.is_file() and entry.suffix.lower() == ".txt":
                try:
                    lines = entry.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError as e:
                    raise NotPublicData("an image list of the data yaml could not be read") from e
                for line in (ln.strip() for ln in lines):
                    if not line:
                        continue
                    q = entry.parent / line[2:] if line.startswith("./") else Path(line).expanduser()
                    places.append(q if q.is_absolute() else root / q)
    return places


def _norm(path: Path) -> str:
    """Lower-case posix text of a resolved path (symlinks followed) without the repository prefix (the repo
    itself is named cilia-agent)."""
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except (OSError, RuntimeError):  # a symlink loop or an unreadable mount: judge the path as written
        p = p.absolute()
    text = p.as_posix().lower()
    root = ROOT.as_posix().lower()
    return text[len(root) :] if text.startswith(root) else text


_FP_CACHE: dict[str, str | None] = {}


def _fingerprint_sha(yaml_path: Path) -> str | None:
    key = str(yaml_path)
    if key not in _FP_CACHE:
        try:
            _FP_CACHE[key] = data_fingerprint(yaml_path, ("train", "val"))["sha256"]
        except (DataFingerprintError, OSError, ValueError, KeyError, TypeError):
            _FP_CACHE[key] = None
    return _FP_CACHE[key]


def run_data(manifest: dict[str, Any] | None, public_yamls: Sequence[Path]) -> tuple[str, str | None]:
    """('synthetic', None) for the MockTrainer, ('public', key) for BBBC038 / coco8, else ('private', None).

    A run counts as public only if its data fingerprint (manifest.data, content-based) equals that of a
    known public dataset yaml, or it is an Ultralytics built-in coco8 dataset."""
    m = manifest or {}
    if m.get("trainer_kind") == "mock":
        return "synthetic", None
    data = m.get("data")
    if not isinstance(data, dict):
        return "private", None
    builtin = data.get("builtin")
    if isinstance(builtin, str):
        return ("public", "coco8") if "coco8" in builtin.lower() else ("private", None)
    sha = data.get("sha256")
    for y in public_yamls:
        try:
            key = public_data_name(y)
        except NotPublicData:
            continue
        if sha and Path(y).expanduser().is_file() and _fingerprint_sha(Path(y).expanduser()) == sha:
            return "public", key
    return "private", None


@dataclass
class Gallery:
    images: list[tuple[str, str]]  # (label, data URI)
    index_uri: str | None
    caption: str
    warning: str | None = None
    index_path: Path | None = None  # the page links it relatively (no home path in the page source)


def load_gallery(
    gdir: Path | None, data_kind: str, campaign_id: str | None, data_key: str | None = None
) -> tuple[Gallery | None, str]:
    """The public mask gallery (or None) and the text shown instead. Nothing is read unless the run's data
    is public AND the folder name says bbbc038/coco8; then its manifest must say so too."""
    if data_kind == "synthetic":
        return None, "No masks: synthetic run (the MockTrainer trains no model)."
    if data_kind != "public":
        return None, "mask gallery is private (patient data), opened separately"
    if gdir is None and data_key == "coco8":
        return None, "No mask gallery is drawn for coco8 (pass --gallery DIR to embed one)."
    if gdir is None:
        return None, "No mask gallery for this run (the 'real' subcommand draws one; or pass --gallery DIR)."
    gdir = Path(gdir).expanduser()
    if not any(mk in gdir.name.lower() for mk in PUBLIC_MARKERS):
        return None, "mask gallery is private (patient data), opened separately"
    gman = read_json(gdir / "manifest.json") if gdir.is_dir() else None
    if gman is None:
        return None, "No mask gallery found in the given folder."
    if str(gman.get("dataset_name", "")).lower() not in PUBLIC_MARKERS:
        return None, "mask gallery is private (patient data), opened separately"
    images = []
    for png in sorted(gdir.glob("contact_*.png")):
        if png.stat().st_size <= MAX_EMBED_BYTES:
            b64 = base64.b64encode(png.read_bytes()).decode("ascii")
            images.append((png.stem.removeprefix("contact_"), f"data:image/png;base64,{b64}"))
    index = gdir / "index.html"
    warning = None
    if campaign_id and campaign_id not in json.dumps(gman.get("argv", [])):
        warning = "This gallery was drawn for a different run (its checkpoint is not from this run)."
    n_eval, split = gman.get("n_images_evaluated"), gman.get("split", "val")
    caption = (
        f"Masks of the best checkpoint on {n_eval} {split} images (public data): ground truth vs prediction. "
        "Open the gallery for the per-image panels and numbers."
    )
    found = index.resolve() if index.is_file() else None
    return Gallery(images, found.as_uri() if found else None, caption, warning, found), ""


# --- the run as a whole ------------------------------------------------------------------------------------
@dataclass
class RunView:
    run_dir: Path
    manifest: dict[str, Any]
    records: list[dict[str, Any]]
    decisions: list[Decision]
    reflections: dict[int, Reflection]
    search_result: dict[str, Any] | None
    failure_result: dict[str, Any] | None  # search_result.server_failure.json (the LLM server failed)
    steps_source: str  # transcript | console | none
    data_kind: str
    data_key: str | None
    gallery: Gallery | None
    gallery_text: str
    live_curve: list[dict[str, Any]]
    files_used: list[str]
    skipped_lines: int

    @property
    def finished(self) -> bool:
        return self.search_result is not None

    @property
    def server_failure(self) -> bool:
        """campaign.run_one ended the run because the Ollama server failed (not a result; to be redone)."""
        return self.failure_result is not None or self.manifest.get("status") == "llm_server_failure"

    @property
    def n_failed_decisions(self) -> int:
        return sum(d.failed for d in self.decisions)

    @property
    def method(self) -> str:
        return str(self.manifest.get("method") or self._first_record("method"))

    @property
    def trainer_kind(self) -> str:
        return str(self.manifest.get("trainer_kind") or self._first_record("trainer_kind"))

    def _first_record(self, key: str) -> Any:
        """A field of the first trial record ('?' if there is none: a malformed file must not crash a page)."""
        return (self.records[0].get(key) if self.records else None) or "?"

    @property
    def uses_llm(self) -> bool:
        """False for the baselines and the references (no LLM: no decisions, no lessons); an unknown method
        counts as an LLM run (the page then looks as before)."""
        return self.method not in NON_LLM_METHODS

    @property
    def is_reference(self) -> bool:
        return self.method in REFERENCE_METHODS

    @property
    def repeat(self) -> int | None:
        r = self.manifest.get("repeat")
        return r if isinstance(r, int) and not isinstance(r, bool) else None

    def gpu_used(self) -> float:
        """GPU-seconds charged so far (the search result's total once it exists)."""
        used = num((self.search_result or self.failure_result or {}).get("gpu_seconds_used"))
        return used if used is not None else sum(_charged(r) for r in self.records)

    def stop_text(self, *, short: bool = False) -> str:
        """Why the run ended, in words; a reference is not a search, so it has no stop reason of its own."""
        if self.is_reference:
            return REFERENCE_TEXT
        reason = str((self.search_result or {}).get("stop_reason", "?"))
        if reason == "searcher_stop" and not self.uses_llm:
            return "the method stopped (no more proposals)"
        return (STOP_SHORT if short else STOP_WORDS).get(reason, reason)

    def scored(self) -> list[dict[str, Any]]:
        return [r for r in self.records if _score(r) is not None]

    def best(self) -> dict[str, Any] | None:
        if self.search_result and self.search_result.get("selected_trial_id"):
            for r in self.records:
                if r.get("trial_id") == self.search_result["selected_trial_id"]:
                    return r
        scored = self.scored()
        return max(scored, key=lambda r: (_score(r), -index_of(r))) if scored else None


def _score(rec: dict[str, Any], key: str = "val_mask_map50_95") -> float | None:
    res = _dict(rec.get("result"))
    v = res.get(key)
    return float(v) if res.get("status") in SCORED and isinstance(v, int | float) else None


def resolve_run_dir(path: Path) -> Path | None:
    """The search folder (with manifest.json or trials.jsonl) for campaigns/viva_X or the folder itself."""
    path = Path(path).expanduser()
    if (path / "manifest.json").is_file() or (path / "trials.jsonl").is_file():
        return path
    found = sorted(p.parent for p in path.glob("*/r*/manifest.json"))
    if not found:
        return None
    preferred = [p for p in found if p.parent.name == "llm_reflection"]
    return (preferred or found)[0]


def run_gallery_dir(campaign_id: Any) -> Path | None:
    """The per-run copy of the BBBC038 gallery (``bbbc038_demo_<campaign_id>`` next to the shared one); None
    for a campaign id that is not a plain folder name."""
    if not isinstance(campaign_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_id):
        return None
    return DEFAULT_GALLERY.parent / f"{DEFAULT_GALLERY.name}_{campaign_id}"


def find_gallery(campaign_id: Any) -> Path | None:
    """A gallery drawn for this very run (its manifest's argv names the run): the per-run copy first, then the
    shared folder, which the latest 'real' run overwrites."""
    if not isinstance(campaign_id, str) or not campaign_id:
        return None
    for gdir in (run_gallery_dir(campaign_id), DEFAULT_GALLERY):
        if gdir is not None and gdir.is_dir():
            gman = read_json(gdir / "manifest.json") or {}
            if campaign_id in json.dumps(gman.get("argv", [])):
                return gdir
    return None


def run_state(run_dir: Path) -> str:
    """'complete', 'error' (campaign.run_one gave up because the LLM server failed and renamed the result) or
    'open' (still being written, or interrupted). campaign.run_one writes search_result.json at the end of the
    search and only then llm_transcript.jsonl and the final manifest, so a result alone is not the end yet."""
    manifest = read_json(run_dir / "manifest.json") or {}
    status = manifest.get("status")
    if status == "llm_server_failure" or (run_dir / FAILURE_RESULT).is_file():
        return "error"
    result = run_dir / "search_result.json"
    if not result.is_file():
        return "open"
    if status != "running":  # 'complete', or a run not written by campaign.run_one (no status at all)
        return "complete"
    try:
        age = time.time() - result.stat().st_mtime
    except OSError:
        age = 0.0
    return "complete" if age > RESULT_GRACE_S else "open"  # a crash after the search leaves 'running'


def load_run(
    run_dir: Path,
    *,
    console: Sequence[str] | None = None,
    gallery_dir: Path | None = None,
    public_yamls: Sequence[Path] = (DEFAULT_PUBLIC_DATA,),
) -> RunView:
    run_dir = Path(run_dir)
    files: list[str] = []
    skipped = 0

    def jsonl(name: str, *, listed: bool = True) -> list[dict[str, Any]]:
        nonlocal skipped
        p = run_dir / name
        if not p.is_file():
            return []
        if listed:
            files.append(name)
        rows, n_bad = read_jsonl(p)
        skipped += n_bad
        return rows

    manifest = read_json(run_dir / "manifest.json") or {}
    if manifest:
        files.append("manifest.json")
    records = sorted(jsonl("trials.jsonl"), key=index_of)
    events = jsonl("events.jsonl", listed=False)  # listed below only if something from it is shown
    transcript = jsonl("llm_transcript.jsonl")
    search_result = read_json(run_dir / "search_result.json")
    if search_result is not None:
        files.append("search_result.json")
    failure_result = None if search_result is not None else read_json(run_dir / FAILURE_RESULT)
    if failure_result is not None:
        files.append(FAILURE_RESULT)
    if transcript:
        decisions, reflections = parse_transcript(transcript)
        source = "transcript"
    elif console:
        decisions, reflections = parse_console(console)
        source = "console"
        files.append("console output of viva_demo.py")
    else:
        decisions, reflections, source = [], {}, "none"
    mark_outcomes(
        decisions,
        events,
        trial_indices=(index_of(r) for r in records),
        search_over=search_result is not None or failure_result is not None,
    )
    if decisions and any(e.get("event") in OUTCOME_EVENTS for e in events):
        files.append("events.jsonl")  # why decisions failed / were rejected
    live_curve: list[dict[str, Any]] = []
    if search_result is None and failure_result is None:
        trial_id = (
            f"{manifest.get('method', 'llm_reflection')}-r{manifest.get('repeat', 0)}-t{len(records):02d}"
        )
        curve_file = run_dir / "trials" / trial_id / "curve.jsonl"
        if curve_file.is_file():
            live_curve, n_bad = read_jsonl(curve_file)
            skipped += n_bad
            files.append(f"trials/{trial_id}/curve.jsonl")
    kind, key = run_data(manifest, public_yamls)
    if gallery_dir is None and kind == "public" and key == "bbbc038":
        gallery_dir = find_gallery(manifest.get("campaign_id"))
    gallery, gallery_text = load_gallery(gallery_dir, kind, manifest.get("campaign_id"), key)
    return RunView(
        run_dir=run_dir,
        manifest=manifest,
        records=records,
        decisions=decisions,
        reflections=reflections,
        search_result=search_result,
        failure_result=failure_result,
        steps_source=source,
        data_kind=kind,
        data_key=key,
        gallery=gallery,
        gallery_text=gallery_text,
        live_curve=live_curve,
        files_used=files,
        skipped_lines=skipped,
    )


# --- SVG charts --------------------------------------------------------------------------------------------
def nice_step(span: float, target: int = 5) -> float:
    if span <= 0:
        return 1.0
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            return m * mag
    return 10 * mag


def score_ceiling(values: Iterable[float | None]) -> float:
    vals = [v for v in values if isinstance(v, int | float)]
    top = max(vals, default=0.1) * 1.08
    unit = 0.2 if top > 0.6 else 0.1  # keeps the axis at <= 7 round ticks
    return round(min(1.0, max(0.1, math.ceil(round(top / unit, 6)) * unit)), 6)


def score_ticks(ymax: float, n_max: int = 7) -> list[float]:
    """Round ticks 0 .. ymax (ymax is a multiple of 0.1): at most ``n_max`` intervals, ending exactly at ymax."""
    for step in (0.1, 0.2, 0.25, 0.5):
        n = ymax / step
        if abs(n - round(n)) < 1e-6 and round(n) <= n_max:
            return [round(k * step, 6) for k in range(round(n) + 1)]
    return [0.0, round(ymax / 2, 6), ymax]


def tick_label(v: float) -> str:
    return f"{v:.2f}" if abs(v * 10 - round(v * 10)) > 1e-6 else f"{v:.1f}"


def svg_curve(points: Sequence[dict[str, Any]], epochs_requested: int, ymax: float) -> str:
    """Small learning curve: val mask mAP50-95 per epoch (one series, so no legend)."""
    pts = [
        (int(p["epoch"]), float(p["val_mask_map50_95"]))
        for p in points
        if isinstance(p, dict)
        and isinstance(p.get("epoch"), int)
        and isinstance(p.get("val_mask_map50_95"), int | float)
    ]
    if not pts:
        return '<div class="muted small">no learning curve (no finished epoch)</div>'
    w, h, left, right, top, bottom = 380, 170, 46, 16, 16, 34
    emax = max([epochs_requested, *(e for e, _ in pts), 2])

    def x(e: float) -> float:
        return left + (e - 1) / (emax - 1) * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - v / ymax) * (h - top - bottom)

    parts = [f'<svg class="curve" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">']
    for v in score_ticks(ymax, 3):
        parts.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        parts.append(
            f'<text class="tick" x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{tick_label(v)}</text>'
        )
    parts.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    for e in sorted({1, emax}):
        parts.append(f'<text class="tick" x="{x(e):.1f}" y="{h - 16}" text-anchor="middle">{e}</text>')
    parts.append(
        f'<text class="tick" x="{(left + w - right) / 2:.1f}" y="{h - 3}" text-anchor="middle">epoch</text>'
    )
    poly = " ".join(f"{x(e):.1f},{y(v):.1f}" for e, v in pts)
    parts.append(f'<polyline class="s1line" points="{poly}"/>')
    best = max(pts, key=lambda ev: ev[1])
    for e, v in pts:
        r = 5 if (e, v) == best else 3
        parts.append(
            f'<circle class="s1dot" cx="{x(e):.1f}" cy="{y(v):.1f}" r="{r}"><title>epoch {e}: {v:.4f}</title></circle>'
        )
    bx, by = x(best[0]), y(best[1])
    anchor = "end" if bx > w - 70 else "start"
    dx = -8 if anchor == "end" else 8
    parts.append(
        f'<text class="dlabel" x="{bx + dx:.1f}" y="{by - 8:.1f}" text-anchor="{anchor}">{best[1]:.3f}</text>'
    )
    if pts[-1][0] < epochs_requested:
        parts.append(
            f'<text class="tick" x="{w - right}" y="{top + 4}" text-anchor="end">'
            f"{pts[-1][0]} of {epochs_requested} epochs</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_progress(records: Sequence[dict[str, Any]], total: float, ymax: float) -> str:
    """Best score so far vs GPU-seconds spent; actual scores filled, the agent's predictions hollow."""
    w, h, left, right, top, bottom = 1100, 380, 64, 30, 26, 52
    xmax = max(total, *(_spent_after(r) for r in records), 1.0)

    def x(s: float) -> float:
        return left + s / xmax * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - v / ymax) * (h - top - bottom)

    p = [f'<svg class="progress" viewBox="0 0 {w} {h}" width="100%" role="img">']
    for v in score_ticks(ymax):
        p.append(f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>')
        p.append(
            f'<text class="tick" x="{left - 8}" y="{y(v) + 5:.1f}" text-anchor="end">{tick_label(v)}</text>'
        )
    xs = nice_step(xmax, 6)
    s = 0.0
    while s <= xmax + 1e-9:
        p.append(f'<text class="tick" x="{x(s):.1f}" y="{h - 28}" text-anchor="middle">{s:.0f}</text>')
        s += xs
    p.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    p.append(
        f'<text class="tick" x="{(left + w - right) / 2:.1f}" y="{h - 6}" text-anchor="middle">'
        "GPU-seconds spent (training only; LLM thinking time is free)</text>"
    )
    p.append(
        f'<text class="tick" x="14" y="{(top + h - bottom) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {(top + h - bottom) / 2:.1f})">val mask mAP50-95</text>'
    )
    p.append(f'<line class="budget" x1="{x(total):.1f}" x2="{x(total):.1f}" y1="{top}" y2="{y(0):.1f}"/>')
    p.append(
        f'<text class="tick" x="{x(total) - 6:.1f}" y="{top + 12}" text-anchor="end">budget {total:.0f} s</text>'
    )
    best: float | None = None
    path: list[str] = []
    for r in records:
        sc, xx = _score(r), x(_spent_after(r))
        if sc is not None and (best is None or sc > best):
            if best is None:
                path.append(f"M{xx:.1f},{y(sc):.1f}")
            else:
                path.append(f"H{xx:.1f}V{y(sc):.1f}")
            best = sc
    if path and records:
        path.append(f"H{x(_spent_after(records[-1])):.1f}")
        p.append(f'<path class="s1line best" d="{"".join(path)}"/>')
    best = None
    for r in records:
        sc, xx, t = _score(r), x(_spent_after(r)), tid(r.get("trial_index"))
        pred = _dict(r.get("plan")).get("expected_val_map")
        before = best
        if sc is not None and (best is None or sc > best):
            best = sc
        if isinstance(pred, int | float) and sc is not None:
            p.append(
                f'<line class="err" x1="{xx:.1f}" x2="{xx:.1f}" y1="{y(sc):.1f}" y2="{y(min(pred, ymax)):.1f}"/>'
            )
        if isinstance(pred, int | float):
            p.append(
                f'<circle class="pred" cx="{xx:.1f}" cy="{y(min(pred, ymax)):.1f}" r="7">'
                f"<title>{t} predicted {pred:.3f}</title></circle>"
            )
        if sc is None:
            p.append(f'<text class="fail" x="{xx:.1f}" y="{y(0) - 6:.1f}" text-anchor="middle">✕</text>')
            p.append(
                f'<text class="dlabel" x="{xx:.1f}" y="{y(0) - 24:.1f}" text-anchor="middle">{t} failed</text>'
            )
            continue
        p.append(
            f'<circle class="s1dot ring" cx="{xx:.1f}" cy="{y(sc):.1f}" r="7"><title>{t}: actual {sc:.4f}'
            f"{f', predicted {pred:.3f}' if isinstance(pred, int | float) else ''}</title></circle>"
        )
        lx, ly, anchor = _label_spot(
            xx,
            y(sc),
            pred=y(min(pred, ymax)) if isinstance(pred, int | float) else None,
            line_before=None if before is None else y(before),
            line_after=y(best) if best is not None else None,
        )
        p.append(f'<text class="dlabel" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}">{t}</text>')
    p.append("</svg>")
    return "".join(p)


def _label_spot(
    x: float, y: float, *, pred: float | None, line_before: float | None, line_after: float | None
) -> tuple[float, float, str]:
    """Where a trial label goes (text baseline): above the dot, else below-right of it, else to its right,
    whichever does not cross the predicted marker or the best-so-far line (both in pixel y)."""

    def clear(baseline: float, levels: Sequence[float | None]) -> bool:
        top, bottom = baseline - 16, baseline + 6  # 15 px text plus a small margin
        return all(v is None or not (top <= v <= bottom) for v in levels)

    candidates = [
        (x, y - 14, "middle", (pred, line_before, line_after)),  # centred: crosses both line segments
        (x + 11, y + 24, "start", (line_after,)),  # right of the vertical step and of the marker
        (x + 12, y + 5, "start", (line_after,)),
    ]
    if pred is not None and pred < y:  # the grey connector to the prediction runs up through a centred label
        candidates = candidates[1:]
    for lx, ly, anchor, levels in candidates:
        if clear(ly, levels):
            return lx, ly, anchor
    return x, y - 14, "middle"


def _spent_after(rec: dict[str, Any]) -> float:
    b = rec.get("budget") or {}
    try:
        return float(b["total_gpu_seconds"]) - float(b["remaining_after"])
    except (KeyError, TypeError, ValueError):
        return 0.0


# --- HTML --------------------------------------------------------------------------------------------------
CSS = """
:root{--surface:#ffffff;--page:#f4f5f7;--ink:#191919;--ink2:#555;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.12);--s1:#257de0;--s2:#f47230;--good:#0aac23;--goodtext:#006c10;--warn:#fbb315;
--crit:#dc3c3d;--chip:#eef1f5}
*{box-sizing:border-box}
html{font-size:19px}
body{margin:0;background:var(--page);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
line-height:1.45}
main{max-width:1240px;margin:0 auto;padding:24px 32px 64px}
h1{font-size:1.85rem;margin:0 0 .35rem;letter-spacing:-.01em}
h2{font-size:1.35rem;margin:2.1rem 0 .7rem}
h3{font-size:1.15rem;margin:0}
.muted{color:var(--ink2)} .small{font-size:.86rem}
.livebar{position:sticky;top:0;z-index:5;background:#e8f1fc;border-bottom:1px solid #b9d4f5;padding:6px 32px;
font-size:.9rem;display:flex;gap:24px;align-items:center}
.livebar label{cursor:pointer;user-select:none}
.head{display:flex;justify-content:space-between;gap:24px;align-items:flex-start}
.pill{display:inline-flex;align-items:center;gap:10px;font-weight:700;font-size:1.15rem;padding:8px 18px;
border-radius:999px;border:2px solid;white-space:nowrap}
.pill .dot{width:12px;height:12px;border-radius:50%;background:currentColor}
.pill.running{color:#1757ac;border-color:#84b9f3;background:#eef5fe}
.pill.running .dot{animation:pulse 1.2s ease-in-out infinite}
.pill.finished{color:var(--goodtext);border-color:var(--good);background:#effaf1}
.pill.incomplete{color:#7a5200;border-color:var(--warn);background:#fff7e0}
.pill.error{color:#a32020;border-color:var(--crit);background:#fdeeee}
@keyframes pulse{50%{opacity:.25}}
.stopwhy{font-size:.92rem;margin-top:6px;text-align:right}
.banner{display:flex;gap:14px;align-items:center;border-radius:12px;padding:14px 18px;margin:16px 0 8px;
font-size:1.12rem;font-weight:650;border:2px solid}
.banner .icon{flex:none;width:30px;height:30px;border-radius:50%;display:flex;align-items:center;
justify-content:center;font-weight:800;color:#fff}
.banner.synthetic{background:#fff7e0;border-color:var(--warn)} .banner.synthetic .icon{background:#b07800}
.banner.real{background:#effaf1;border-color:var(--good)} .banner.real .icon{background:var(--goodtext)}
.banner.private{background:#f1f1f1;border-color:#aaa} .banner.private .icon{background:#666}
.meta{display:flex;flex-wrap:wrap;gap:6px 26px;font-size:.92rem;color:var(--ink2);margin:6px 0}
.meta b{color:var(--ink);font-weight:600}
.budget{margin:14px 0 4px}
.bartrack{height:16px;border-radius:8px;background:#e4e7ec;overflow:hidden}
.barfill{height:100%;background:var(--s1);border-radius:8px}
.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-top:18px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 18px}
.card .k{font-size:.85rem;color:var(--ink2)} .card .v{font-size:1.75rem;font-weight:700;margin-top:2px}
.card .sub{font-size:.85rem;color:var(--ink2)}
.trial{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:18px 22px;
margin:16px 0}
.trial.bestt{border:2px solid var(--good)}
.trial.inprogress{border:2px dashed #84b9f3}
.trial .th{display:flex;align-items:baseline;gap:14px;margin-bottom:10px}
.tid{font-weight:800;font-size:1.3rem;color:#1757ac}
.badge{font-size:.78rem;font-weight:700;padding:3px 10px;border-radius:999px;background:#effaf1;color:var(--goodtext);
border:1px solid var(--good)}
.phase{display:grid;grid-template-columns:130px 1fr;gap:16px;padding:12px 0;border-top:1px solid var(--grid)}
.plabel{font-weight:700;color:var(--ink2);font-size:.9rem;text-transform:uppercase;letter-spacing:.04em;
padding-top:3px}
ol.steps{list-style:none;margin:0;padding:0}
ol.steps li{padding:6px 0 10px;border-bottom:1px dotted var(--grid)} ol.steps li:last-child{border-bottom:0}
.chip{display:inline-block;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.86rem;
font-weight:700;padding:2px 10px;border-radius:6px;background:var(--chip);border:1px solid var(--border);
margin-right:6px}
.chip.check_config{background:#eef5fe;color:#1757ac;border-color:#b6d5f8}
.chip.get_trial_curve{background:#f1edfd;color:#4b32b8;border-color:#cfc5f6}
.chip.run_trial{background:#effaf1;color:var(--goodtext);border-color:#9fdcaa}
.chip.stop{background:#f1f1f1;color:#333;border-color:#bbb}
.chip.repair,.chip.invalid,.chip.llm_error{background:#fdeeee;color:#a32020;border-color:#f2b8b8}
.cfg{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9rem}
.secs{font-size:.8rem;color:var(--ink2);margin-left:8px}
.reason{margin:4px 0 0;font-style:italic;color:#333;max-width:78ch}
.res{margin-top:4px;font-weight:600}
.res.good{color:var(--goodtext)} .res.bad{color:#a32020} .res.info{color:#1757ac}
.res .icon{display:inline-block;width:1.2em}
.res.failed{display:inline-block;background:#fdeeee;border:1px solid #f2b8b8;border-radius:6px;padding:2px 10px}
.change{margin-top:3px;color:#7a5200;font-weight:600}
.trialgrid{display:grid;grid-template-columns:1fr 390px;gap:22px}
.kv{margin:3px 0;display:grid;grid-template-columns:128px 1fr;gap:12px}
.kv b{color:var(--ink2);font-weight:600}
.actions{display:flex;flex-wrap:wrap;gap:6px 22px;font-size:.88rem;color:var(--ink2);margin:6px 0 4px}
.pv{margin-top:10px;max-width:520px}
.pvrow{display:grid;grid-template-columns:92px 1fr 64px;gap:10px;align-items:center;margin:5px 0;font-size:.95rem}
.pvtrack{height:14px;background:#eef0f3;border-radius:7px;overflow:hidden}
.pvfill{height:100%;border-radius:7px} .pvfill.actual{background:var(--s1)}
.pvfill.pred{background:#fff;border:2px solid var(--s2);border-radius:7px}
.pvval{font-variant-numeric:tabular-nums;font-weight:700;text-align:right}
.lesson{font-size:1.02rem;max-width:80ch}
.sup{display:inline-block;margin-top:6px;font-weight:700;padding:2px 12px;border-radius:999px;border:1px solid}
.sup.yes{color:var(--goodtext);border-color:var(--good);background:#effaf1}
.sup.no{color:#a32020;border-color:var(--crit);background:#fdeeee}
.sup.unclear,.sup.none{color:#555;border-color:#bbb;background:#f4f4f4}
.endcard{background:var(--surface);border:2px solid #bbb;border-radius:14px;padding:16px 22px;margin:16px 0}
.note{background:#fff7e0;border-left:4px solid var(--warn);padding:8px 14px;border-radius:6px;margin:10px 0;
font-size:.95rem}
table{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--border);
border-radius:12px;overflow:hidden;font-size:.92rem}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--grid)}
th{background:#f7f8fa;color:var(--ink2);font-weight:600;white-space:nowrap}
td.nw{white-space:nowrap}
td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.bestrow td{background:#f3fbf4;font-weight:600}
.chartcard{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px 16px;margin-top:14px}
.legend{display:flex;gap:26px;font-size:.92rem;color:var(--ink2);margin:4px 0 6px 6px;flex-wrap:wrap}
.lg{display:inline-flex;align-items:center;gap:8px}
.lg .m{display:inline-block;width:14px;height:14px;border-radius:50%}
.lg .m.a{background:var(--s1)} .lg .m.p{border:2.5px solid var(--s2);background:#fff}
.lg .m.l{width:26px;height:0;border-top:2.5px solid var(--s1);border-radius:0}
svg text{font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
svg .grid{stroke:var(--grid);stroke-width:1} svg .axis{stroke:var(--axis);stroke-width:1}
svg .budget{stroke:#999;stroke-width:1.5}
svg .tick{fill:var(--ink2);font-size:12px} svg.progress .tick{font-size:15px}
svg .dlabel{fill:var(--ink);font-size:12px;font-weight:700} svg.progress .dlabel{font-size:15px}
svg .s1line{fill:none;stroke:var(--s1);stroke-width:2.5;stroke-linejoin:round}
svg .s1dot{fill:var(--s1)} svg .ring{stroke:#fff;stroke-width:2}
svg .pred{fill:#fff;stroke:var(--s2);stroke-width:2.5}
svg .err{stroke:#bbb;stroke-width:1.5} svg .fail{fill:#a32020;font-size:20px;font-weight:700}
.gallery img{width:100%;height:auto;border:1px solid var(--border);border-radius:8px;margin-top:8px}
.private{font-weight:600;padding:14px 18px;background:var(--surface);border:1px solid var(--border);border-radius:12px}
footer{margin-top:40px;font-size:.84rem;color:var(--ink2);border-top:1px solid var(--grid);padding-top:12px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9em}
details{margin-top:10px} summary{cursor:pointer;color:var(--ink2)}
a{color:#1757ac}
.backnav{margin:0 0 12px;font-size:.95rem} .backnav a{font-weight:600;text-decoration:none}
.cards.c3{grid-template-columns:repeat(3,1fr)}
.score{font-weight:700;font-variant-numeric:tabular-nums}
.toc{display:flex;flex-wrap:wrap;gap:8px 22px;margin:12px 0 4px;font-size:.95rem}
td.grp{font-weight:700;vertical-align:top;background:#fafbfc;white-space:nowrap}
td a.open{font-weight:700;font-size:1.02rem}
table.idx th{white-space:normal;vertical-align:bottom} table.idx td{vertical-align:middle}
.case{display:block;width:max-content;max-width:190px;margin-top:4px;font-size:.76rem;font-weight:700;
padding:2px 10px;border-radius:10px;background:#eef5fe;color:#1757ac;border:1px solid #84b9f3;line-height:1.3}
img.thumb{width:200px;height:auto;border:1px solid var(--border);border-radius:6px;display:block}
.tablewrap{overflow-x:auto;border-radius:12px}
@media (max-width:1000px){html{font-size:16px} main{padding:16px 14px 48px} th,td{padding:6px 8px}
.case{max-width:140px}}
.cmdbox{background:var(--surface);border:2px solid #84b9f3;border-radius:14px;padding:16px 22px;margin-top:8px}
.cmd{display:flex;gap:10px;align-items:center;margin:14px 0 2px}
.cmd code{flex:1;background:#14202c;color:#eef3f8;padding:10px 14px;border-radius:8px;font-size:.92rem;
user-select:all;overflow-x:auto;white-space:nowrap}
button.copy{font:inherit;font-size:.86rem;padding:7px 16px;border-radius:8px;border:1px solid #84b9f3;
background:#eef5fe;color:#1757ac;cursor:pointer;font-weight:600}
"""

# Every page restores the scroll position (the final page replaces the last live one in the same tab); only
# the live page reloads itself and, with "follow latest step" ticked, scrolls to the newest step.
SCROLL_JS = """<script>
(function(){var K='demo_ui:'+location.pathname;var y=sessionStorage.getItem(K+':y');
var f=document.getElementById('follow');var latest=document.querySelector('[data-latest]');
if(f){var s=sessionStorage.getItem(K+':follow');if(s!==null){f.checked=(s==='1');}
f.addEventListener('change',function(){sessionStorage.setItem(K+':follow',f.checked?'1':'0');});}
if(f&&f.checked&&latest){latest.scrollIntoView({block:'center'});}else if(y){window.scrollTo(0,parseInt(y,10));}
window.addEventListener('scroll',function(){sessionStorage.setItem(K+':y',String(Math.round(window.scrollY)));});
%(reload)s})();
</script>"""
RELOAD_JS = (
    "setTimeout(function(){sessionStorage.setItem(K+':y',String(Math.round(window.scrollY)));"
    "location.reload();},%d);"
)


def _supported_html(value: str | None) -> str:
    v = value if value in ("yes", "no", "unclear") else "none"
    text = {"yes": "yes", "no": "no", "unclear": "unclear", "none": "-"}[v]
    return f'<span class="sup {v}">hypothesis supported: {text}</span>'


def _step_html(step: Step, tail: str = "") -> str:
    chips = []
    if step.repair:
        chips.append('<span class="chip repair">repair</span>')
    label = {"invalid": "invalid reply", "llm_error": "LLM error"}.get(step.action, step.action)
    chips.append(f'<span class="chip {esc(step.action)}">{esc(label)}</span>')
    head = "".join(chips)
    if step.config is not None:
        head += f'<span class="cfg">{esc(cfg_short(step.config))}</span>'
    if step.curve_of:
        head += f'<span class="cfg">trial {esc(step.curve_of)}</span>'
    if isinstance(step.seconds, int | float):
        head += f'<span class="secs">LLM {step.seconds:.1f} s</span>'
    out = [f"<li>{head}"]
    if step.changes:
        out.append(f'<div class="change">agent changed the config: {esc(", ".join(step.changes))}</div>')
    if step.reasoning:
        out.append(f'<div class="reason">“{esc(step.reasoning)}”</div>')
    if step.result:
        icon = {"good": "✓", "bad": "✕", "info": "→"}.get(step.tone, "→")
        out.append(
            f'<div class="res {esc(step.tone)}"><span class="icon">{icon}</span>tool result: {esc(step.result)}</div>'
        )
    if step.rejected:
        out.append(
            f'<div class="res bad"><span class="icon">✕</span>not accepted: {esc("; ".join(step.rejected))}'
            " → asked to repair</div>"
        )
    if step.note:
        out.append(f'<div class="res info"><span class="icon">→</span>{esc(step.note)}</div>')
    out.append(f"{tail}</li>")
    return "".join(out)


def _failed_html(d: Decision) -> str:
    """The red lines under the last step of a decision that ended without a proposal."""
    out = []
    if d.fail_errors:
        out.append(
            f'<div class="res bad"><span class="icon">✕</span>not accepted: {esc("; ".join(d.fail_errors))}</div>'
        )
    reason = d.fail_reason
    words = FAIL_WORDS.get(reason or "")
    label = f"{reason}: {words}" if words else reason
    what = f"decision failed ({label})" if label else "decision failed"
    then = "the search ended after it" if d.last_attempt else "the agent is asked again"
    out.append(
        f'<div class="res bad failed"><span class="icon">✕</span>{esc(what)}: no GPU charged, {esc(then)}</div>'
    )
    return "".join(out)


def _decisions_html(decisions: Sequence[Decision]) -> str:
    out = []
    for d in decisions:
        if d.runner_rejected:
            out.append(
                f'<div class="note">The runner rejected the previous proposal: {esc("; ".join(d.runner_rejected))}'
                "</div>"
            )
        out.append('<ol class="steps">')
        failed = _failed_html(d) if d.failed else ""
        for i, s in enumerate(d.steps):
            out.append(_step_html(s, tail=failed if i == len(d.steps) - 1 else ""))
        if failed and not d.steps:
            out.append(f"<li>{failed}</li>")
        out.append("</ol>")
    return "".join(out)


def _pv_html(pred: Any, actual: float | None, scale: float) -> str:
    def row(label: str, v: Any, cls: str) -> str:
        if not isinstance(v, int | float):
            return (
                f'<div class="pvrow"><span>{label}</span><span class="pvtrack"></span>'
                '<span class="pvval">-</span></div>'
            )
        pct = max(0.0, min(100.0, v / scale * 100))
        return (
            f'<div class="pvrow"><span>{label}</span><span class="pvtrack"><span class="pvfill {cls}" '
            f'style="display:block;width:{pct:.1f}%"></span></span><span class="pvval">{v:.3f}</span></div>'
        )

    diff = ""
    if isinstance(pred, int | float) and actual is not None:
        diff = (
            f'<div class="small muted">prediction error {actual - pred:+.3f} (actual minus predicted)</div>'
        )
    return (
        '<div class="pv"><div class="small muted">val mask mAP50-95: the agent\'s prediction vs the result</div>'
        f"{row('predicted', pred, 'pred')}{row('actual', actual, 'actual')}{diff}</div>"
    )


def _requested_epochs(cfg: dict[str, Any]) -> int:
    e = cfg.get("epochs")
    return e if isinstance(e, int) and not isinstance(e, bool) and e > 0 else 2


def tpe_startup(manifest: dict[str, Any]) -> int:
    """TPE's number of random start-up draws: the manifest's tpe.n_startup_trials if it has one, else 3."""
    n = _dict(manifest.get("tpe")).get("n_startup_trials")
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else TPE_STARTUP_DEFAULT


def tpe_labels(records: Sequence[dict[str, Any]], n: int) -> dict[int, str]:
    """Who chose each TPE trial: a random start-up draw while fewer than ``n`` earlier trials were scored
    (Optuna counts only scored trials; a failed one is told as FAIL), afterwards the TPE model."""
    labels: dict[int, str] = {}
    scored = draws = 0
    for r in records:  # sorted by trial index
        if scored < n:
            draws += 1
            labels[index_of(r)] = (
                f"random start-up draw ({draws} of {n})"
                if draws <= n
                else f"random start-up draw (one more: a failed trial does not count towards the {n})"
            )
        else:
            labels[index_of(r)] = "TPE model, built on the earlier scores"
        scored += _score(r) is not None
    return labels


def _proposed_by(view: RunView, rec: dict[str, Any]) -> str:
    if view.method == "tpe":
        return tpe_labels(view.records, tpe_startup(view.manifest)).get(index_of(rec), "Optuna's TPE sampler")
    return PROPOSED_BY.get(view.method, "the method (no LLM)")


def _trial_html(view: RunView, rec: dict[str, Any], decisions: Sequence[Decision], scale: float) -> str:
    ti = index_of(rec)
    res, plan, bud = _dict(rec.get("result")), _dict(rec.get("plan")), _dict(rec.get("budget"))
    best = view.best()
    is_best = best is not None and best.get("trial_id") == rec.get("trial_id") and not view.is_reference
    raw_cfg = rec.get("config")  # a dict, or TrialConfig.short() text in an odd file
    cfg = _dict(raw_cfg)
    out = [f'<section class="trial{" bestt" if is_best else ""}" id="trial-{ti}">']
    badge = '<span class="badge">BEST (selected)</span>' if is_best else ""
    out.append(
        f'<div class="th"><span class="tid">{tid(ti)}</span>'
        f"<h3>Trial {ti + 1 if ti >= 0 else '?'}: {esc(cfg_short(raw_cfg))}</h3>{badge}</div>"
    )
    if view.uses_llm:
        out.append('<div class="phase"><div class="plabel">Decision</div><div>')
        if decisions:
            out.append(_decisions_html(decisions))
        else:
            out.append(f'<div class="muted">{esc(_no_steps_text(view))}</div>')
        out.append("</div></div>")
    else:
        who = _proposed_by(view, rec)
        out.append(f'<div class="phase"><div class="plabel">Proposed by</div><div>{esc(who)}</div></div>')
    sc, sc50 = _score(rec), _score(rec, "val_mask_map50")
    status = str(res.get("status", "?"))
    out.append('<div class="phase"><div class="plabel">Trial</div><div class="trialgrid"><div>')
    out.append(f'<div class="kv"><b>configuration</b>{esc(cfg_words(raw_cfg))}</div>')
    if plan.get("hypothesis"):
        out.append(f'<div class="kv"><b>hypothesis</b>{esc(plan["hypothesis"])}</div>')
    if plan.get("expected_effect"):
        out.append(f'<div class="kv"><b>expected</b>{esc(plan["expected_effect"])}</div>')
    out.append(
        f'<div class="kv"><b>outcome</b>{esc(STATUS_WORDS.get(status, status))}, '
        f"{esc(res.get('epochs_completed', '?'))}/{esc(cfg.get('epochs', '?'))} epochs, "
        f"{fnum(bud.get('charged_gpu_seconds'), 0)} GPU-s, mAP50 {fnum(sc50)}"
        + ("" if view.is_reference else f"; {fnum(bud.get('remaining_after'), 0)} s left")
        + "</div>"
    )
    if view.uses_llm:
        out.append(_pv_html(plan.get("expected_val_map"), sc, scale))
    else:
        out.append(
            f'<div class="kv"><b>score</b><span><span class="score">{fnum(sc, 4)}</span> val mask mAP50-95</span></div>'
        )
    out.append(
        '</div><div><div class="small muted">learning curve (val mask mAP50-95 per epoch)</div>'
        f"{svg_curve(_list(res.get('curve')), _requested_epochs(cfg), scale)}</div></div></div>"
    )
    if not view.uses_llm:  # no lesson to show: the method has no LLM
        out.append("</section>")
        return "".join(out)
    refl = view.reflections.get(ti)
    lesson = rec.get("reflection") or (refl.lesson if refl else None)
    supported = rec.get("hypothesis_supported") or (refl.supported if refl else None)
    out.append('<div class="phase"><div class="plabel">Reflection</div><div>')
    if lesson:
        refl_s = num(refl.seconds) if refl else None
        secs = f'<span class="secs">LLM {refl_s:.1f} s</span>' if refl_s else ""
        out.append(f'<div class="lesson">Lesson: “{esc(lesson)}”{secs}</div>{_supported_html(supported)}')
    elif refl and refl.error:
        out.append(f'<div class="res bad">reflection failed: {esc(refl.error)}</div>')
    elif view.method == "llm_no_reflection":
        out.append('<div class="muted">no reflection (this is the ablation without lessons)</div>')
    else:
        out.append('<div class="muted">no lesson recorded</div>')
    out.append("</div></div></section>")
    return "".join(out)


def _no_steps_text(view: RunView) -> str:
    if view.finished:
        return "no transcript of the LLM calls found (llm_transcript.jsonl)"
    return (
        "the LLM calls appear when the search ends (llm_transcript.jsonl is written at the end); "
        "start the demo with demo_ui.py quick/real to see them live"
    )


def _inprogress_html(view: RunView, decisions: Sequence[Decision], scale: float, *, live: bool) -> str:
    """The decision after the last finished trial: still going (live), or where an unfinished run ended."""
    ti = len(view.records)
    title = "Next decision (in progress)" if live else "Last decision (the search did not finish)"
    out = [f'<section class="trial inprogress" id="trial-{ti}">']
    out.append(f'<div class="th"><span class="tid">{tid(ti)}</span><h3>{title}</h3></div>')
    out.append('<div class="phase"><div class="plabel">Decision</div><div>')
    if decisions:
        out.append(_decisions_html(decisions))
    last = decisions[-1].steps[-1] if decisions and decisions[-1].steps else None
    if not live:
        if view.server_failure:
            msg, icon = "The search ended here: the LLM server failed (this run is not a result).", "✕"
        else:
            msg, icon = "The search ended here (error or interrupted).", "✕"
    elif last is not None and last.action == "stop":
        msg, icon = "The agent decided to stop; writing the results ...", "…"
    elif last is not None and last.action == "run_trial":
        msg, icon = "Training this configuration now; then the agent writes its reflection ...", "…"
    elif view.steps_source == "none":
        msg, icon = "The agent is working (its LLM calls are shown when the search ends) ...", "…"
    else:
        msg, icon = "The agent is thinking (LLM call in progress) ...", "…"
    latest = " data-latest" if live else ""
    tone = "info" if live else "bad"
    out.append(
        f'<div class="res {tone}"{latest}><span class="icon">{icon}</span>{esc(msg)}</div></div></div>'
    )
    if view.live_curve:
        epochs = cfg_fields(last.config).get("epochs") if last is not None else None
        seen = [p.get("epoch") for p in view.live_curve]
        req = (
            int(epochs)
            if epochs and epochs.isdigit()
            else max([e for e in seen if isinstance(e, int) and not isinstance(e, bool)] or [2])
        )
        n_ep = f"{len(view.live_curve)} epoch{'' if len(view.live_curve) == 1 else 's'}"
        what = (
            f"live learning curve ({n_ep} so far)"
            if live
            else f"learning curve of the unfinished trial ({n_ep})"
        )
        out.append(
            '<div class="phase"><div class="plabel">Training</div><div><div class="small muted">'
            f"{what}</div>{svg_curve(view.live_curve, req, scale)}</div></div>"
        )
    out.append("</section>")
    return "".join(out)


def _end_html(view: RunView, decisions: Sequence[Decision], *, live: bool) -> str:
    title = "Reference run" if view.is_reference else "End of the search"
    out = [
        f'<section class="endcard" id="end"{" data-latest" if live else ""}><div class="th"><h3>{title}: '
        f"{esc(view.stop_text())}</h3></div>"
    ]
    if decisions:
        out.append(
            '<div class="phase"><div class="plabel">Decision</div><div>'
            f"{_decisions_html(decisions)}</div></div>"
        )
    best = view.best()
    if best is not None:
        out.append(
            f'<div class="kv"><b>{"result" if view.is_reference else "selected"}</b>{tid(best.get("trial_index"))} '
            f"({esc(cfg_words(best.get('config')))}) with val mask mAP50-95 {fnum(_score(best), 4)}</div>"
        )
    out.append("</section>")
    return "".join(out)


def _header_html(view: RunView, *, live: bool, phase_note: str | None, failed: bool) -> str:
    m = view.manifest
    if view.finished:
        cls, label = "finished", "FINISHED"
        sub = view.stop_text() if view.is_reference else f"stop reason: {view.stop_text()}"
    elif view.server_failure:
        cls, label = "error", "ENDED WITH AN ERROR"
        sub = "the LLM server (Ollama) failed during the search; this run is not a result"
    elif failed:
        cls, label, sub = "error", "ENDED WITH AN ERROR", "the demo stopped before the search finished"
    elif live:
        cls, label, sub = "running", "RUNNING", "this page refreshes itself every 3 s"
    else:
        cls, label, sub = "incomplete", "INCOMPLETE", "no search_result.json (still running or interrupted)"
    if phase_note:
        sub = phase_note
    if view.is_reference:
        h1, space = (
            "Cilia-agent: reference training (fixed configuration)",
            "no search (one fixed configuration)",
        )
    else:
        h1 = (
            "Cilia-agent: LLM agent searching segmentation settings"
            if view.uses_llm
            else "Cilia-agent: baseline search of segmentation settings"
        )
        space = f"{m.get('space_size', '?')} configurations"
    repeat = f"<span><b>repeat</b> r{view.repeat}</span>" if view.repeat is not None else ""
    out = [
        f'<div class="head"><div><h1>{esc(h1)}</h1>'
        f'<div class="meta"><span><b>method</b> {esc(METHOD_WORDS.get(view.method, view.method))}</span>'
        f"<span><b>run</b> {esc(m.get('campaign_id', view.run_dir.name))}</span>{repeat}"
        f"<span><b>search space</b> {esc(space)}</span>"
        f"<span><b>started</b> {esc(_started(m))}</span></div></div>"
        f'<div><span class="pill {cls}"><span class="dot"></span>{label}</span>'
        f'<div class="stopwhy muted">{esc(sub)}</div></div></div>'
    ]
    task = _dict(_dict(m.get("llm")).get("settings")).get("task_description")
    if view.trainer_kind == "mock":
        out.append(
            '<div class="banner synthetic"><span class="icon">!</span>'
            "SYNTHETIC scores (MockTrainer formula) - not real training</div>"
        )
    elif view.data_kind == "public":
        name = PUBLIC_NAMES.get(view.data_key or "", view.data_key or "public data")
        device = m.get("device")
        out.append(
            '<div class="banner real"><span class="icon">✓</span>'
            f"REAL training (Ultralytics) on public data: {esc(name)}"
            f"{f' - device {esc(device)}' if device else ''}</div>"
        )
        if view.uses_llm and (task is None or "cilia" in str(task).lower()):
            out.append(
                '<div class="small muted">Note: the agent\'s task text still describes the cilia dataset '
                f"(this run was recorded before viva_demo.py matched the task text to the data); the images are {esc(name)}.</div>"
            )
    else:
        out.append(
            '<div class="banner private"><span class="icon">i</span>'
            "REAL training (Ultralytics) on private data - no images are shown on this page</div>"
        )
    llm_line = (
        _llm_line(m) if view.uses_llm else "<span><b>LLM</b> none (this method does not use an LLM)</span>"
    )
    out.append(f'<div class="meta">{llm_line}</div>')
    total = num(m.get("budget_gpu_seconds")) or 0.0
    spent = view.gpu_used()
    if view.is_reference:  # trained with a time cap only, not from a search budget
        out.append(
            f'<div class="budget"><div class="meta"><span><b>GPU used</b> {spent:.0f} GPU-s</span>'
            f"<span>{esc(REFERENCE_TEXT)}</span></div></div>"
        )
        return "".join(out)
    pct = 0 if total <= 0 else max(0.0, min(100.0, spent / total * 100))
    charged = "(LLM thinking time is not charged)" if view.uses_llm else ""
    out.append(
        f'<div class="budget"><div class="meta"><span><b>GPU budget</b> {spent:.0f} of {total:.0f} GPU-s spent '
        f"({pct:.0f}%)</span><span>minimum trial {fint(m.get('min_trial_seconds'))} s</span>"
        f"<span>{charged}</span></div>"
        f'<div class="bartrack"><div class="barfill" style="width:{pct:.1f}%"></div></div></div>'
    )
    return "".join(out)


def _started(m: dict[str, Any]) -> str:
    return str(m.get("started_at", "?")).replace("T", " ").replace("+00:00", " UTC")


def _charged(rec: dict[str, Any]) -> float:
    v = _dict(rec.get("budget")).get("charged_gpu_seconds")
    return float(v) if isinstance(v, int | float) else 0.0


def _llm_line(m: dict[str, Any]) -> str:
    llm = _dict(m.get("llm"))
    model, digest = llm.get("model"), str(llm.get("digest") or "")
    if not llm:
        return "<span><b>LLM</b> unknown (not recorded in the manifest)</span>"
    if model == "fake" or llm.get("client") == "FakeLLMClient":
        return (
            "<span><b>LLM</b> scripted stand-in (--fake-llm): fixed order of untried configs, "
            "NOT an intelligent model</span>"
        )
    host = urlparse(str(_dict(llm.get("settings")).get("base_url") or "")).hostname or ""
    where = (
        "local Ollama, loopback only"
        if host in ("127.0.0.1", "localhost", "::1")
        else "Ollama (not a loopback address!)"
    )
    version = f", Ollama {esc(llm['server_version'])}" if llm.get("server_version") else ""
    size = _dict(llm.get("details")).get("parameter_size") or ""
    return (
        f"<span><b>LLM</b> {esc(model)}{f' ({esc(size)})' if size else ''}, digest "
        f"<code>{esc(digest[:12])}</code>, {where}{version}</span>"
    )


def llm_totals(view: RunView) -> tuple[dict[str, Any], bool]:
    """The run's LLM usage counters and whether they are a running sum of the finished trials ('so far')."""
    sr = view.search_result or view.failure_result
    if sr and isinstance(sr.get("llm"), dict):
        return sr["llm"], False
    llm: dict[str, Any] = {}
    for r in view.records:
        for k, v in _dict(r.get("llm")).items():
            if isinstance(v, int | float):
                llm[k] = llm.get(k, 0) + v
    return llm, True


def n_trials(view: RunView) -> Any:
    sr = view.search_result or view.failure_result
    return sr.get("n_trials") if sr else len(view.records)


def _cards_html(view: RunView) -> str:
    llm, running_sum = llm_totals(view)
    so_far = " so far" if running_sum else ""
    best = view.best()
    count = n_trials(view)
    n_failed = sum(1 for r in view.records if _score(r) is None)
    n_dec = view.n_failed_decisions
    dec_text = f"{n_dec} failed decision{'' if n_dec == 1 else 's'} (no GPU charged)" if n_dec else ""
    cards = [
        (
            "trials",
            fint(count),
            f"{n_failed} failed" if n_failed else "all scored" if view.records else "",
        ),
        (
            "best val mask mAP50-95",
            fnum(_score(best)) if best else "-",
            f"{tid(best.get('trial_index'))}, mAP50 {fnum(_score(best, 'val_mask_map50'))}" if best else "",
        ),
    ]
    if not view.uses_llm:  # no LLM: its counters are all zero, the GPU time says more
        total = num(view.manifest.get("budget_gpu_seconds"))
        sub = (
            "one training with a time cap"
            if view.is_reference
            else (f"of {fint(total)} budget" if total else "")
        )
        cards.append(("GPU-s used", fint(view.gpu_used()), sub))
        if view.is_reference:
            cards[1] = ("val mask mAP50-95", *cards[1][1:])
        return _cards_div(cards, cls="cards c3")
    cards += [
        ("LLM calls" + so_far, fint(llm.get("calls")), f"{fint(llm.get('wall_seconds'))} s generation"),
        (
            "invalid actions / repairs",
            f"{fint(llm.get('invalid_actions', 0))} / {fint(llm.get('repairs', 0))}",
            dec_text or "schema-constrained JSON replies",
        ),
        (
            "tokens" + so_far,
            fint((num(llm.get("prompt_tokens")) or 0) + (num(llm.get("output_tokens")) or 0)),
            f"{fint(llm.get('prompt_tokens'))} prompt + {fint(llm.get('output_tokens'))} output",
        ),
    ]
    return _cards_div(cards)


def _cards_div(cards: Sequence[tuple[str, str, str]], cls: str = "cards") -> str:
    body = "".join(
        f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
        f'<div class="sub">{esc(s)}</div></div>'
        for k, v, s in cards
    )
    return f'<div class="{cls}">{body}</div>'


def _table_html(view: RunView) -> str:
    best = view.best()
    llm = view.uses_llm  # the prediction and hypothesis columns exist only for the LLM agent
    rows = []
    for r in view.records:
        res, plan, cfg = _dict(r.get("result")), _dict(r.get("plan")), _dict(r.get("config"))
        # one fixed reference trial is not a selection: no star, no highlight
        is_best = best is not None and best.get("trial_id") == r.get("trial_id") and not view.is_reference
        status = str(res.get("status", "?"))
        pred = f'<td class="num">{fnum(plan.get("expected_val_map"))}</td>' if llm else ""
        hyp = f"<td>{esc(r.get('hypothesis_supported') or '-')}</td>" if llm else ""
        rows.append(
            f'<tr class="{"bestrow" if is_best else ""}"><td class="nw">{tid(r.get("trial_index"))}{" ★" if is_best else ""}</td>'
            f"<td><code>{esc(cfg_short(r.get('config')))}</code></td><td>{esc(status)}</td>"
            f'<td class="num">{esc(res.get("epochs_completed", "?"))}/{esc(cfg.get("epochs", "?"))}</td>'
            f'<td class="num">{fnum(_charged(r), 0)}</td>{pred}'
            f'<td class="num">{fnum(_score(r), 4)}</td><td class="num">{fnum(_score(r, "val_mask_map50"), 4)}</td>'
            f"{hyp}</tr>"
        )
    if not rows:
        return '<div class="muted">no finished trial yet</div>'
    pred_h = '<th class="num">predicted</th>' if llm else ""
    hyp_h = "<th>hypothesis supported</th>" if llm else ""
    return (
        "<table><thead><tr><th>trial</th><th>config</th><th>status</th>"
        f'<th class="num">epochs</th><th class="num">GPU-s</th>{pred_h}'
        f'<th class="num">val mAP50-95</th><th class="num">val mAP50</th>{hyp_h}</tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _gallery_html(view: RunView) -> str:
    g = view.gallery
    if g is None:
        return f'<div class="private">{esc(view.gallery_text)}</div>'
    out = ['<div class="card gallery">']
    if g.warning:
        out.append(f'<div class="note">{esc(g.warning)}</div>')
    out.append(f"<div>{esc(g.caption)}</div>")
    href = (rel_href(g.index_path, view.run_dir) if g.index_path else "") or g.index_uri
    if href:  # relative, so the page source names no home folder; file:// only without a relative path
        out.append(
            f'<div style="margin-top:6px"><a href="{html.escape(href, quote=True)}">open the full mask gallery</a>'
            "</div>"
        )
    for label, uri in g.images:
        out.append(f'<div class="small muted" style="margin-top:12px">contact sheet: {esc(label)}</div>')
        out.append(f'<img alt="mask contact sheet {esc(label)}" src="{uri}">')
    out.append("</div>")
    return "".join(out)


ACTIONS_LEGEND = (
    '<div class="actions">'
    '<span><span class="chip check_config">check_config</span>ask the cost tool: valid? fits the budget? (free)</span>'
    '<span><span class="chip get_trial_curve">get_trial_curve</span>read an earlier learning curve (free)</span>'
    '<span><span class="chip run_trial">run_trial</span>train it (spends GPU budget)</span>'
    '<span><span class="chip stop">stop</span>end the search</span>'
    '<span><span class="chip repair">repair</span>corrected reply after a rejected one</span>'
    "</div>"
)


def _timeline_intro(view: RunView) -> str:
    """The heading and explanation above the per-trial cards."""
    shorthand = "Config shorthand: model size / image size / epochs / learning rate / augmentation."
    if view.uses_llm:
        return (
            "<h2>What the agent did, step by step</h2>"
            '<div class="small muted">Each trial: the agent\'s decision (every LLM call: the action it chose, '
            "its reasoning and the tool result), the training run it asked for, and the lesson it wrote "
            f"afterwards. {shorthand}</div>{ACTIONS_LEGEND}"
        )
    if view.is_reference:
        what = (
            "No search: one fixed configuration (configs/references.yaml), trained once for this seed with a "
            "time cap only, outside the search budget; the paper reports it next to the searches."
        )
        return f'<h2>The reference training</h2><div class="small muted">{esc(what)} {shorthand}</div>'
    how = METHOD_HOW.get(view.method, "proposed by the method").format(n=tpe_startup(view.manifest))
    what = (
        f"This baseline uses no LLM: each trial was {how}. "
        "So there are no decisions, reasoning or lessons to show, only the trials and their results."
    )
    return f'<h2>The trials, one by one</h2><div class="small muted">{esc(what)} {shorthand}</div>'


def render_page(
    view: RunView,
    *,
    live: bool = False,
    phase_note: str | None = None,
    failed: bool = False,
    index_href: str | None = None,
) -> str:
    """The whole page. ``live`` = the run is in progress and somebody re-renders it (reload every 3 s).
    ``index_href`` = relative link to campaigns/index.html (default: found next to the run, if it exists)."""
    by_trial: dict[int, list[Decision]] = {}
    for d in view.decisions:
        by_trial.setdefault(d.trial_index, []).append(d)
    scores: list[float | None] = []
    for r in view.records:
        scores += [_score(r), _dict(r.get("plan")).get("expected_val_map")]
        curve = _list(_dict(r.get("result")).get("curve"))
        scores += [p.get("val_mask_map50_95") for p in curve if isinstance(p, dict)]
    scores += [p.get("val_mask_map50_95") for p in view.live_curve]
    scale = score_ceiling(scores)
    timeline = [_trial_html(view, r, by_trial.get(index_of(r), []), scale) for r in view.records]
    n = len(view.records)
    if not view.finished and (live or by_trial.get(n) or view.live_curve):
        timeline.append(_inprogress_html(view, by_trial.get(n, []), scale, live=live))
    elif view.finished:
        timeline.append(_end_html(view, by_trial.get(n, []), live=live))
    if not timeline:
        timeline.append('<div class="muted">no trial yet</div>')
    total = float(view.manifest.get("budget_gpu_seconds") or 0) or max(
        [_spent_after(r) for r in view.records] or [1]
    )
    chart = ""
    if view.records and not view.is_reference:  # one fixed trial: nothing to plot over the budget
        predicted = (
            '<span class="lg"><span class="m p"></span>score the agent predicted before the trial</span>'
            if view.uses_llm
            else ""
        )
        chart = (
            '<div class="chartcard"><div class="legend">'
            '<span class="lg"><span class="m l"></span>best score so far</span>'
            f'<span class="lg"><span class="m a"></span>actual score of a trial</span>{predicted}</div>'
            f"{svg_progress(view.records, total, scale)}</div>"
        )
    notes = []
    if view.skipped_lines:
        notes.append(f"{view.skipped_lines} incomplete line(s) skipped (a file is still being written).")
    if view.steps_source == "console":
        notes.append(
            "Decision steps are read live from the console; the full transcript replaces them at the end."
        )
    livebar = ""
    if live:
        livebar = (
            '<div class="livebar"><span><b>LIVE</b>: refreshes every 3 s</span>'
            '<label><input type="checkbox" id="follow" checked> follow latest step</label></div>'
        )
    note_html = "".join(f'<div class="note">{esc(t)}</div>' for t in notes)
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    files = ", ".join(view.files_used) or "none"
    script = SCROLL_JS % {"reload": RELOAD_JS % RELOAD_EVERY_MS if live else ""}
    href = index_href if index_href is not None else find_index_href(view.run_dir)
    back = (
        f'<div class="backnav"><a href="{html.escape(href, quote=True)}">← back to all runs</a></div>'
        if href
        else ""
    )
    label = str(view.manifest.get("campaign_id", ""))
    if view.repeat is not None and not label.startswith("viva_"):
        label += f" {view.method} r{view.repeat}"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{'[live] ' if live else ''}cilia-agent demo - {esc(label)}</title>"
        f"<style>{CSS}</style></head><body>{livebar}<main>{back}"
        f"{_header_html(view, live=live, phase_note=phase_note, failed=failed)}"
        f"{_cards_html(view)}"
        f"{_timeline_intro(view)}"
        f"{note_html}"
        f"{''.join(timeline)}"
        f"<h2>All trials{' (SYNTHETIC scores)' if view.trainer_kind == 'mock' else ''}</h2>"
        f"{_table_html(view)}{chart}"
        "<h2>Masks</h2>"
        f"{_gallery_html(view)}"
        f"<footer>run folder: <code>{esc(rel_to_repo(view.run_dir))}</code> · files used: {esc(files)} · "
        f"generated {esc(generated)} by scripts/demo_ui.py</footer>"
        f"</main>{script}</body></html>"
    )


def write_page(run_dir: Path, page: str) -> Path:
    """Atomic write of <run_dir>/demo.html (a reloading browser never sees half a file)."""
    return write_atomic(Path(run_dir) / PAGE_NAME, page)


def write_atomic(out: Path, page: str) -> Path:
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(page, encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(tmp, out)
            break
        except PermissionError:  # Windows: the browser may hold the file open for a moment
            if attempt == 9:
                raise
            time.sleep(0.1)
    return out


def render_run(
    run_dir: Path,
    *,
    console: Sequence[str] | None = None,
    gallery_dir: Path | None = None,
    public_yamls: Sequence[Path] = (DEFAULT_PUBLIC_DATA,),
    live: bool = False,
    phase_note: str | None = None,
    failed: bool = False,
) -> Path:
    view = load_run(run_dir, console=console, gallery_dir=gallery_dir, public_yamls=public_yamls)
    return write_page(run_dir, render_page(view, live=live, phase_note=phase_note, failed=failed))


# --- the index of all runs ---------------------------------------------------------------------------------
INDEX_NAME = "index.html"
INDEX_MARK = '<meta name="generator" content="cilia-agent scripts/demo_ui.py index">'  # how run pages find it
MAIN_CAMPAIGN = "main_v1"
OVERNIGHT_CAMPAIGN = "overnight_exploratory_v1"
MAIN_METHODS = (*SEARCH_METHODS, *REFERENCE_METHODS)
OVERNIGHT_METHODS = ("llm_reflection", "tpe")
CASE_STUDY = ("llm_reflection", 1)  # the paper's decision trace table shows this main_v1 run
SUMMARY_CSV = ROOT / "results" / MAIN_CAMPAIGN / "tables" / "summary_paper.csv"
MAX_SYNTHETIC = 6  # synthetic demo runs listed, newest first
THUMB_WIDTH = 400  # px of the contact-sheet thumbnail (shown at 200 px: sharp on a retina screen)
_REPEAT_DIR = re.compile(r"r(\d+)")


@dataclass
class IndexEntry:
    campaign: str
    method: str
    repeat: int
    view: RunView  # an empty view if the run could not be read (see ``error``)
    section: str  # main | overnight | public | synthetic | private | unreadable (a viva run not read)
    active: bool = False  # another process is still writing this run: its live page is left alone
    # 'could not be read (KeyError)' / 'page could not be rendered (...)': the row says only this, no link
    error: str | None = None

    @property
    def run_dir(self) -> Path:
        return self.view.run_dir


def find_runs(campaigns: Path) -> list[tuple[str, str, int, Path]]:
    """(campaign, method, repeat, run folder) of every run the index lists: main_v1 (its six methods),
    overnight_exploratory_v1 (llm_reflection, tpe) and the viva_* demo runs. Anything else (the _pilot folder,
    other campaigns, logs/) and folders without trials.jsonl are skipped."""
    try:
        cdirs = sorted(p for p in Path(campaigns).iterdir() if p.is_dir())
    except OSError:
        return []
    found: list[tuple[str, str, int, Path]] = []
    for cdir in cdirs:
        if cdir.name == MAIN_CAMPAIGN or cdir.name.startswith("viva_"):
            methods: Sequence[str] = MAIN_METHODS
        elif cdir.name == OVERNIGHT_CAMPAIGN:
            methods = OVERNIGHT_METHODS
        else:
            continue
        for method in methods:
            mdir = cdir / method
            if not mdir.is_dir():
                continue
            reps = []
            for rdir in mdir.iterdir():
                m = _REPEAT_DIR.fullmatch(rdir.name)
                if m and rdir.is_dir() and (rdir / "trials.jsonl").is_file():
                    reps.append((int(m.group(1)), rdir))
            found += [(cdir.name, method, k, rdir) for k, rdir in sorted(reps)]
    return found


def llm_kind(view: RunView) -> str:
    """'none' (the method has no LLM), 'fake' (the scripted stand-in of --fake-llm) or 'local' (Ollama)."""
    if not view.uses_llm:
        return "none"
    llm = _dict(view.manifest.get("llm"))
    return "fake" if llm.get("model") == "fake" or llm.get("client") == "FakeLLMClient" else "local"


def run_section(campaign: str, view: RunView) -> str:
    """Where the index lists a run. A viva run is 'public' only if the data check of the run page says so
    (content fingerprint of a known public dataset or the coco8 built-in); MockTrainer runs are 'synthetic'
    whatever their LLM; real training on any other data is 'private' (listed without images).

    The LLM does not decide the section, the trainer does: a real public training driven by the scripted
    --fake-llm stand-in stays in 'public' (its scores and masks are real; the synthetic section says
    'MockTrainer scores'), and its row's LLM column names the scripted stand-in."""
    if campaign == MAIN_CAMPAIGN:
        return "main"
    if campaign == OVERNIGHT_CAMPAIGN:
        return "overnight"
    if view.trainer_kind == "mock" or view.data_kind == "synthetic":
        return "synthetic"
    return "public" if view.data_kind == "public" else "private"


def empty_view(run_dir: Path) -> RunView:
    """The stand-in view of a run folder that could not be read (no data, no images)."""
    return RunView(
        run_dir=Path(run_dir),
        manifest={},
        records=[],
        decisions=[],
        reflections={},
        search_result=None,
        failure_result=None,
        steps_source="none",
        data_kind="private",
        data_key=None,
        gallery=None,
        gallery_text="",
        live_curve=[],
        files_used=[],
        skipped_lines=0,
    )


def unreadable(what: str, exc: BaseException) -> str:
    """The row text of a run that failed: the exception type only (its message may quote file content)."""
    return f"{what} ({type(exc).__name__})"


def load_index(campaigns: Path, *, public_yamls: Sequence[Path] = (DEFAULT_PUBLIC_DATA,)) -> list[IndexEntry]:
    """Every listed run with its section; a run folder that cannot be read becomes a placeholder entry (its
    row says so) instead of stopping the whole index and the double-click launcher."""
    entries = []
    for campaign, method, repeat, run_dir in find_runs(campaigns):
        try:
            view = load_run(run_dir, public_yamls=public_yamls)
            active = run_state(run_dir) == "open" and time.time() - _latest_mtime(run_dir) < INACTIVE_AFTER_S
            entry = IndexEntry(campaign, method, repeat, view, run_section(campaign, view), active)
        except Exception as exc:  # a malformed file of one run; the others are still listed
            section = {MAIN_CAMPAIGN: "main", OVERNIGHT_CAMPAIGN: "overnight"}.get(campaign, "unreadable")
            entry = IndexEntry(
                campaign,
                method,
                repeat,
                empty_view(run_dir),
                section,
                error=unreadable("could not be read", exc),
            )
        entries.append(entry)
    return entries


def rel_href(target: Path, start: Path) -> str:
    """URL-quoted relative link from folder ``start`` to ``target`` ('' if there is no relative path)."""
    try:
        rel = os.path.relpath(Path(target).resolve(), Path(start).resolve())
    except ValueError:  # Windows: another drive
        return ""
    return quote(Path(rel).as_posix(), safe="/._-~")


def find_index_href(run_dir: Path) -> str:
    """Relative link from a run page to the index of all runs (campaigns/index.html written by ``index``), or
    '' if there is none: the folder up to three levels above the run must hold an index.html of ours."""
    try:
        here = Path(run_dir).resolve()
    except OSError:
        return ""
    for parent in list(here.parents)[:3]:
        idx = parent / INDEX_NAME
        try:
            if idx.is_file():
                with idx.open(encoding="utf-8", errors="replace") as f:
                    if INDEX_MARK in f.read(4096):
                        return rel_href(idx, here)
        except OSError:
            continue
    return ""


def paper_test_scores(path: Path = SUMMARY_CSV) -> list[tuple[str, str]]:
    """(method label, 'mean ± std') of the held-out test mask mAP50-95, read from the paper's summary table
    (results/main_v1/tables/summary_paper.csv; nothing is computed here)."""
    try:
        with Path(path).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error, UnicodeDecodeError):
        return []
    return [(r["Method"], r["Test mAP50-95"]) for r in rows if r.get("Method") and r.get("Test mAP50-95")]


def public_thumbnail(view: RunView) -> str | None:
    """A small data URI of the run's first mask contact sheet, ONLY for a gallery that passed all three public
    checks of the run page (the run's data fingerprint, the folder name, the gallery manifest) and was drawn
    for this very run; None otherwise."""
    g = view.gallery
    if g is None or view.data_kind != "public" or g.warning or not g.images:
        return None
    uri = g.images[0][1]
    try:
        raw = base64.b64decode(uri.split(",", 1)[1])
    except (IndexError, ValueError):
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            small = im.convert("RGB")
            small.thumbnail((THUMB_WIDTH, THUMB_WIDTH * 8))
            buf = io.BytesIO()
            small.save(buf, format="JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # no PIL or an unreadable image: the sheet itself if it is small
        return uri if len(uri) <= 1_500_000 else None


def _state_text(e: IndexEntry) -> str | None:
    if e.active:
        return "running now"
    if e.view.finished:
        return None
    if e.view.server_failure:
        return "ended with an error (LLM server)"
    return "incomplete (no result)"


def _page_href(e: IndexEntry, base: Path) -> str:
    """Relative link to the run's page ('' for a run without a page of this index run)."""
    return "" if e.error is not None else rel_href(e.run_dir / PAGE_NAME, base)


def _linked(e: IndexEntry, base: Path, text: str) -> str:
    """``text`` (escaped) as a link to the run's page: the first cell of a row links too, so the page stays
    one click away when a narrow window hides the 'open' column."""
    href = _page_href(e, base)
    return f'<a href="{html.escape(href, quote=True)}">{esc(text)}</a>' if href else esc(text)


def _open_cell(e: IndexEntry, base: Path) -> str:
    href = _page_href(e, base)
    return (
        f'<td><a class="open" href="{html.escape(href, quote=True)}">open</a></td>' if href else "<td>-</td>"
    )


def _llm_calls(e: IndexEntry) -> str:
    return fint(llm_totals(e.view)[0].get("calls")) if e.view.uses_llm else "-"


def _score_cells(view: RunView) -> str:
    best = view.best()
    return (
        f'<td class="num"><b>{fnum(_score(best) if best else None)}</b></td>'
        f'<td class="num">{fnum(_score(best, "val_mask_map50") if best else None)}</td>'
    )


def _search_table(entries: Sequence[IndexEntry], base: Path, *, case_study: bool) -> str:
    """One row per run, grouped by method (the method cell spans its repeats)."""
    if not entries:
        return '<div class="muted">no runs found</div>'
    rows = []
    methods = [m for m in MAIN_METHODS if any(e.method == m for e in entries)]
    for method in methods:
        group = sorted((e for e in entries if e.method == method), key=lambda e: e.repeat)
        for i, e in enumerate(group):
            first = ""
            if i == 0:
                first = (
                    f'<td class="grp" rowspan="{len(group)}" title="{esc(METHOD_WORDS.get(method, method))}">'
                    f"{esc(METHOD_SHORT.get(method, method))}</td>"
                )
            rows.append(f"<tr>{first}{_search_cells(e, base, case_study=case_study)}</tr>")
    return _table_wrap(
        '<table class="idx"><thead><tr><th>method</th><th>repeat</th><th class="num">trials</th>'
        '<th class="num">GPU-s used</th><th class="num">selected val mask mAP50-95</th>'
        '<th class="num">val mAP50</th><th class="num">LLM calls</th><th>stop reason</th><th>page</th></tr>'
        f"</thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _table_wrap(table: str) -> str:
    """A wide table scrolls sideways in a narrow window instead of pushing its last column off-screen."""
    return f'<div class="tablewrap">{table}</div>'


def _search_cells(e: IndexEntry, base: Path, *, case_study: bool) -> str:
    """The cells of a main_v1 / overnight row after the method cell (8 columns)."""
    error = e.error
    if error is None:
        try:
            case = ""
            if case_study and (e.method, e.repeat) == CASE_STUDY:
                case = '<span class="case">case study in the paper (decision trace table)</span>'
            return (
                f"<td>{_linked(e, base, f'r{e.repeat}')}{case}</td>"
                f'<td class="num">{fint(n_trials(e.view))}</td><td class="num">{fint(e.view.gpu_used())}</td>'
                f'{_score_cells(e.view)}<td class="num">{_llm_calls(e)}</td>'
                f"<td>{esc(_state_text(e) or e.view.stop_text(short=True))}</td>{_open_cell(e, base)}"
            )
        except Exception as exc:  # a value of an odd type in one run: this row only
            error = unreadable("could not be read", exc)
    return f'<td>r{e.repeat}</td><td class="muted" colspan="6">{esc(error)}</td><td>-</td>'


def _space_text(entries: Sequence[IndexEntry]) -> str:
    """'budget 2400 GPU-s per search, 108 configurations (yolov8n, yolov8s)' from the search manifests."""
    budgets, spaces, models = set(), set(), []
    for e in entries:
        if e.error is not None or e.view.is_reference:
            continue
        m = e.view.manifest
        if num(m.get("budget_gpu_seconds")) is not None:
            budgets.add(num(m.get("budget_gpu_seconds")))
        if isinstance(m.get("space_size"), int):
            spaces.add(m["space_size"])
        for name in _list(_dict(m.get("space_dimensions")).get("model")):
            short = str(name).removesuffix("-seg")
            if short not in models:
                models.append(short)
    parts = []
    if budgets:
        parts.append("budget " + " / ".join(fint(b) for b in sorted(budgets)) + " GPU-s per search")
    if spaces:
        what = " / ".join(str(s) for s in sorted(spaces)) + " configurations"
        if models:
            what += " (" + ", ".join(models) + ")"
        parts.append(f"search space {what}")
    return ", ".join(parts)


def _llm_cell(view: RunView) -> str:
    kind = llm_kind(view)
    if kind == "fake":
        return "scripted stand-in (--fake-llm), not intelligent"
    if kind == "none":
        return "none"
    return str(_dict(view.manifest.get("llm")).get("model") or "local LLM")


def _viva_cells(e: IndexEntry, base: Path, *, masks: bool) -> str:
    """The cells of a viva row after the run cell (6 columns, 7 with the masks)."""
    cells = (
        f"<td>{esc(_llm_cell(e.view))}</td>"
        f'<td class="num">{fint(n_trials(e.view))}</td>{_score_cells(e.view)}'
        f'<td class="num">{_llm_calls(e)}</td>'
        f"<td>{esc(_state_text(e) or e.view.stop_text(short=True))}</td>"
    )
    if masks:
        thumb = public_thumbnail(e.view)
        if thumb:
            cells += (
                f'<td><img class="thumb" alt="mask contact sheet (public BBBC038 images)" src="{thumb}"></td>'
            )
        elif e.view.gallery is not None and e.view.gallery.warning:
            cells += '<td class="muted small">gallery drawn for another run: not shown</td>'
        else:
            cells += '<td class="muted small">no mask gallery for this run</td>'
    return cells


def _viva_rows(entries: Sequence[IndexEntry], base: Path, *, masks: bool) -> str:
    rows = []
    for e in entries:
        error = e.error
        if error is None:
            try:
                cells = _viva_cells(e, base, masks=masks)
            except Exception as exc:  # a value of an odd type in one run: this row only
                error = unreadable("could not be read", exc)
        if error is not None:
            cells = f'<td class="muted" colspan="{7 if masks else 6}">{esc(error)}</td>'
        started = "" if error is not None else esc(_started(e.view.manifest))
        run = (
            f'<td class="nw"><b>{_linked(e, base, e.campaign) if error is None else esc(e.campaign)}</b>'
            f'<div class="small muted">{started}</div></td>'
        )
        rows.append(f"<tr>{run}{cells}{_open_cell(e, base) if error is None else '<td>-</td>'}</tr>")
    head = (
        '<tr><th>run</th><th>LLM</th><th class="num">trials</th><th class="num">best val mask mAP50-95</th>'
        f'<th class="num">val mAP50</th><th class="num">LLM calls</th><th>stop reason</th>'
        f"{'<th>masks (best model, val images)</th>' if masks else ''}<th>page</th></tr>"
    )
    return _table_wrap(f'<table class="idx"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>')


def _newest_first(entries: Iterable[IndexEntry]) -> list[IndexEntry]:
    return sorted(
        entries, key=lambda e: (str(e.view.manifest.get("started_at") or ""), e.campaign), reverse=True
    )


REPO_PLACEHOLDER = "/path/to/cilia-agent"
REPO_PLACEHOLDER_WIN = "C:\\path\\to\\cilia-agent"


def _is_windows(windows: bool | None) -> bool:
    return os.name == "nt" if windows is None else windows


def shell_command(sub: str, *, windows: bool | None = None) -> tuple[str, bool]:
    """The copyable command that runs ``demo_ui.py <sub>`` from the repository, and whether it holds a
    placeholder folder. macOS / Linux: ``cd ~/<folder> && .venv/bin/python ...``; Windows (cmd.exe has no
    ``~``): ``cd /d "%USERPROFILE%\\<folder>" && .venv\\Scripts\\python ...``. A repository outside the home folder
    gets a placeholder path to replace (a page shows no absolute path)."""
    try:
        rel: Path | None = ROOT.relative_to(Path.home())
    except ValueError:
        rel = None
    if _is_windows(windows):
        where = (
            f'"%USERPROFILE%\\{PureWindowsPath(rel.as_posix())}"'
            if rel is not None
            else f'"{REPO_PLACEHOLDER_WIN}"'
        )
        return f"cd /d {where} && .venv\\Scripts\\python scripts\\demo_ui.py {sub}", rel is None
    where = "~/" + shlex.quote(rel.as_posix()) if rel is not None else REPO_PLACEHOLDER
    return f"cd {where} && .venv/bin/python scripts/demo_ui.py {sub}", rel is None


LIVE_COMMANDS = (
    (
        "quick",
        "The agent thinks with the local LLM (Ollama must be running); training is simulated by the "
        "MockTrainer, so the scores are SYNTHETIC.",
    ),
    (
        "quick --fake-llm",
        "No LLM needed: a scripted stand-in picks untried configurations in a fixed order (not intelligent); "
        "SYNTHETIC scores. The quickest check that everything works.",
    ),
    (
        "real --budget 300",
        "REAL short training on the public BBBC038 nuclei images; the local LLM decides (Ollama must be "
        "running). A budget of 5 GPU-minutes, plus LLM time, then the masks of the best model; it refuses any "
        "data that is not public.",
    ),
)
COPY_JS = """<script>
document.querySelectorAll('button.copy').forEach(function(b){b.addEventListener('click',function(){
var t=b.getAttribute('data-cmd');function done(){b.textContent='copied';setTimeout(function(){b.textContent='copy';},1500);}
function fallback(){var a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();
try{document.execCommand('copy');done();}catch(e){}document.body.removeChild(a);}
if(navigator.clipboard&&window.isSecureContext){navigator.clipboard.writeText(t).then(done,fallback);}else{fallback();}
});});
</script>"""


def _cmd_html(command: str) -> str:
    return (
        f'<div class="cmd"><code>{esc(command)}</code>'
        f'<button type="button" class="copy" data-cmd="{esc(command)}">copy</button></div>'
    )


def _live_box(*, windows: bool | None = None) -> str:
    win = _is_windows(windows)
    terminal = "a Command Prompt (cmd.exe)" if win else "the Terminal app"
    out = [
        '<div class="cmdbox"><div><b>This page is a static file: it cannot start programs.</b> To start a demo, '
        f"press <b>copy</b> next to a command, paste it into {terminal} and press Enter; the demo opens "
        "its own live page in the browser (Ctrl+C there stops it).</div>"
    ]
    placeholder = False
    for sub, what in LIVE_COMMANDS:
        command, ph = shell_command(sub, windows=win)
        placeholder |= ph
        out.append(_cmd_html(command))
        out.append(f'<div class="small">{esc(what)}</div>')
    launcher = (
        "" if win else "double-click <b>Demo_Arayuzu.command</b> (in the folder that holds cilia-agent) or "
    )
    out.append(
        f'<div style="margin-top:16px">After a new run, {launcher}run this command to list it here:</div>'
    )
    command, ph = shell_command("index", windows=win)
    out.append(_cmd_html(command))
    if placeholder or ph:
        where = REPO_PLACEHOLDER_WIN if win else REPO_PLACEHOLDER
        out.append(
            f'<div class="note">Replace <code>{esc(where)}</code> by the folder of the cilia-agent repository '
            "(it is not in the home folder, and this page shows no absolute path).</div>"
        )
    out.append("</div>")
    return "".join(out)


SECTIONS = ("main", "overnight", "public", "synthetic", "private", "unreadable")


def index_counts(entries: Sequence[IndexEntry]) -> dict[str, int]:
    by = {s: [e for e in entries if e.section == s] for s in SECTIONS}
    return {
        "main": len(by["main"]),
        "overnight": len(by["overnight"]),
        "public": len(by["public"]),
        "public_with_masks": sum(
            e.error is None and public_thumbnail(e.view) is not None for e in by["public"]
        ),
        "synthetic": len(by["synthetic"]),
        "synthetic_shown": min(len(by["synthetic"]), MAX_SYNTHETIC),
        "private_viva": len(by["private"]),
        "running": sum(e.active for e in entries),
        "errors": sum(e.error is not None for e in entries),  # any section: not read, or no page rendered
    }


def render_index(entries: Sequence[IndexEntry], base: Path, *, summary_csv: Path | None = None) -> str:
    """campaigns/index.html: every run in five sections, with links relative to ``base`` (the index folder)."""
    sec = {s: [e for e in entries if e.section == s] for s in SECTIONS}
    out = []
    # A. the main experiment
    out.append('<h2 id="main">Main experiment on cilia (main_v1, frozen, tag results-v1)</h2>')
    out.append(
        '<div class="banner private"><span class="icon">i</span>'
        "patient data: no images are shown; masks are in a private gallery</div>"
    )
    space = _space_text(sec["main"])
    out.append(
        '<div class="small muted">Real training (Ultralytics) on the cilia data; '
        f"{esc(space + '; ' if space else '')}validation scores: the score each search selected its model by. "
        "The test results are in the paper (the held-out test split was evaluated once, after the "
        "campaign was frozen); this page computes no test score.</div>"
    )
    out.append(_search_table(sec["main"], base, case_study=True))
    tests = paper_test_scores(SUMMARY_CSV if summary_csv is None else summary_csv)
    if tests:
        line = " · ".join(f"{label} {value}" for label, value in tests)
        out.append(
            '<div class="note"><b>held-out test, evaluated once</b> - test mask mAP50-95, mean ± std per '
            f"method (read from results/main_v1/tables/summary_paper.csv): {esc(line)}</div>"
        )
    # B. the overnight exploratory run
    out.append('<h2 id="overnight">Overnight exploratory run on cilia (validation only, 1 repeat)</h2>')
    space = _space_text(sec["overnight"])
    out.append(
        '<div class="small muted">Not part of the frozen experiment and never evaluated on the test split'
        f"{esc('; ' + space if space else '')}. Patient data: no images are shown.</div>"
    )
    out.append(_search_table(sec["overnight"], base, case_study=False))
    # C. public demo data
    out.append('<h2 id="public">Public demo data (BBBC038 nuclei, real short training, masks shown)</h2>')
    out.append(
        '<div class="small muted">Short REAL trainings on public images (viva demos, scripts/demo_ui.py real). '
        "A mask picture is shown only if the run's data fingerprint, the gallery folder name and the gallery's "
        "own manifest all say public data.</div>"
    )
    public = _newest_first(sec["public"])
    out.append(_viva_rows(public, base, masks=True) if public else '<div class="muted">no runs found</div>')
    if sec["private"]:
        out.append(
            '<div class="small muted" style="margin-top:14px">Other viva runs: real training on data that is '
            "not recognised as public (no images):</div>"
        )
        out.append(_viva_rows(_newest_first(sec["private"]), base, masks=False))
    # D. synthetic demos
    out.append('<h2 id="synthetic">Synthetic demos (MockTrainer scores are not real)</h2>')
    out.append(
        '<div class="banner synthetic"><span class="icon">!</span>'
        "SYNTHETIC scores: the MockTrainer computes them from a formula, no model is trained</div>"
    )
    synthetic = _newest_first(sec["synthetic"])
    shown = synthetic[:MAX_SYNTHETIC]
    out.append(_viva_rows(shown, base, masks=False) if shown else '<div class="muted">no runs found</div>')
    older = len(synthetic) - len(shown)
    if older:
        out.append(
            f'<div class="small muted" style="margin-top:6px">{older} older synthetic run'
            f"{'' if older == 1 else 's'} not listed (newest {MAX_SYNTHETIC} shown).</div>"
        )
    if sec["unreadable"]:  # viva runs whose files could not be read: not classified, no page, no images
        out.append(
            '<div class="small muted" style="margin-top:14px">Viva runs that could not be read (no page; '
            "their folders are left as they are):</div>"
        )
        out.append(_viva_rows(sec["unreadable"], base, masks=False))
    # E. live demos
    out.append('<h2 id="live">Start a live demo</h2>')
    out.append(_live_box())
    toc = (
        '<nav class="toc"><a href="#main">Main experiment (main_v1)</a><a href="#overnight">Overnight run</a>'
        '<a href="#public">Public demo data (BBBC038)</a><a href="#synthetic">Synthetic demos</a>'
        '<a href="#live">Start a live demo</a></nav>'
    )
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{INDEX_MARK}'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>cilia-agent demo - all runs</title><style>{CSS}</style></head><body><main>"
        "<h1>cilia-agent demo - all runs</h1>"
        '<div class="muted">Click <b>open</b> to see a run step by step: what the agent decided, the trainings '
        "and their scores. Everything here is read from the run folders in campaigns/.</div>"
        f"{toc}{''.join(out)}"
        f"<footer>generated {esc(generated)} by scripts/demo_ui.py index · the links are relative, so the "
        "campaigns folder can be moved as a whole · no cilia image is shown on this page</footer>"
        f"</main>{COPY_JS}</body></html>"
    )


def build_index(
    campaigns: Path = CAMPAIGNS,
    *,
    public_yamls: Sequence[Path] = (DEFAULT_PUBLIC_DATA,),
    summary_csv: Path | None = None,
) -> tuple[Path, list[IndexEntry], int]:
    """(Re)render the page of every listed run with a link back to the index, then write
    <campaigns>/index.html; a run another process is still writing keeps its live page. A run whose page fails
    is listed without a link (the pages come first, so the index never links a page that was not written).
    Returns the index, the runs and the pages written."""
    campaigns = Path(campaigns)
    entries = load_index(campaigns, public_yamls=public_yamls)
    index = campaigns / INDEX_NAME
    written = 0
    for e in entries:
        if e.error is not None or (e.active and (e.run_dir / PAGE_NAME).is_file()):
            continue
        try:
            write_page(e.run_dir, render_page(e.view, index_href=rel_href(index, e.run_dir)))
        except Exception as exc:  # one odd run must not stop the others (nor the launcher)
            e.error = unreadable("page could not be rendered", exc)
            continue
        written += 1
    write_atomic(index, render_index(entries, campaigns, summary_csv=summary_csv))
    return index, entries, written


# --- commands ----------------------------------------------------------------------------------------------
def _open(page: Path, enabled: bool) -> bool:
    """Open the page in the default browser; False only if that was asked for and did not work."""
    if not enabled:
        return True
    try:
        return bool(webbrowser.open(page.resolve().as_uri()))
    except Exception:  # webbrowser.Error, a broken BROWSER setting
        return False


def _latest_mtime(run_dir: Path) -> float:
    try:
        files = (p for p in run_dir.rglob("*") if p.is_file() and not p.name.startswith(PAGE_NAME))
        return max((p.stat().st_mtime for p in files), default=0.0)  # our own page is not run activity
    except OSError:
        return time.time()


def cmd_show(args: argparse.Namespace) -> int:
    run_dir = resolve_run_dir(args.run_dir)
    if run_dir is None:
        print(
            "no run found (expected manifest.json or */r*/manifest.json in the given folder)", file=sys.stderr
        )
        return 1
    public = [DEFAULT_PUBLIC_DATA, *([Path(args.data)] if args.data else [])]
    gallery = Path(args.gallery).expanduser() if args.gallery else None
    opened = noted = False
    while True:
        state = run_state(run_dir)  # 'error' (LLM server failure) is an end too: the page says so
        active = state == "open" and time.time() - _latest_mtime(run_dir) < INACTIVE_AFTER_S
        page = render_run(run_dir, gallery_dir=gallery, public_yamls=public, live=active)
        if not opened:
            print(f"page: {rel_to_repo(page)}")
            _open(page, not args.no_open)
            opened = True
        if not active:
            return 0
        if not noted:
            print("the run is still in progress: re-rendering every 2 s until it ends (Ctrl+C to stop)")
            noted = True
        try:
            time.sleep(RENDER_EVERY_S)
        except KeyboardInterrupt:
            render_run(run_dir, gallery_dir=gallery, public_yamls=public, live=False)
            return 130


def _pump(stream: Any, sink: list[str]) -> None:
    for line in stream:
        sys.stdout.write(line)
        sys.stdout.flush()
        sink.append(line.rstrip("\r\n"))


def _new_run(before: set[str]) -> Path | None:
    new = sorted(p for p in CAMPAIGNS.glob("viva_*") if p.name not in before and p.is_dir())
    return resolve_run_dir(new[-1]) if new else None


@dataclass
class DemoRun:
    run_dir: Path | None
    returncode: int
    console: list[str]
    opened: bool = False  # the live page was opened in the browser already


def run_viva(viva_args: list[str], *, public_yamls: Sequence[Path], open_browser: bool) -> DemoRun:
    """Run viva_demo.py as a child process (its output stays on this terminal) and re-render the page every
    2 s; returns when it exits. The page is opened once, as soon as the run folder exists."""
    before = {p.name for p in CAMPAIGNS.glob("viva_*")}
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    cmd = [sys.executable, "-u", str(VIVA_DEMO), *viva_args]
    print(scrub("starting: python scripts/viva_demo.py " + " ".join(viva_args)), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    console: list[str] = []
    pump = threading.Thread(target=_pump, args=(proc.stdout, console), daemon=True)
    pump.start()
    run_dir: Path | None = None
    opened = False
    last_render = 0.0
    try:
        while proc.poll() is None:
            run_dir = run_dir or _new_run(before)
            if run_dir is not None and time.monotonic() - last_render >= RENDER_EVERY_S:
                page = render_run(run_dir, console=list(console), public_yamls=public_yamls, live=True)
                last_render = time.monotonic()
                if not opened:
                    print(f"[demo_ui] live page: {rel_to_repo(page)}", flush=True)
                    _open(page, open_browser)
                    opened = True
            time.sleep(0.25)  # find the run folder quickly; render every RENDER_EVERY_S
    except KeyboardInterrupt:
        print("\n[demo_ui] interrupted; waiting for viva_demo.py to stop ...", flush=True)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
    proc.wait()
    pump.join(timeout=5)
    run_dir = run_dir or _new_run(before)
    return DemoRun(run_dir, proc.returncode, console, opened)


def _finish(
    demo: DemoRun, *, public_yamls: Sequence[Path], open_browser: bool, gallery: Path | None = None
) -> int:
    if demo.run_dir is None:
        print(f"[demo_ui] viva_demo.py ended (exit {demo.returncode}) before a run folder existed; no page")
        return demo.returncode or 1
    failed = not (demo.run_dir / "search_result.json").is_file()
    page = render_run(
        demo.run_dir, console=demo.console, gallery_dir=gallery, public_yamls=public_yamls, failed=failed
    )
    print(f"[demo_ui] page: {rel_to_repo(page)}")
    if not demo.opened:  # the run ended before its first live render
        _open(page, open_browser)
    return 0 if not failed and demo.returncode == 0 else (demo.returncode or 1)


def cmd_quick(args: argparse.Namespace) -> int:
    viva = [
        *(["--fake-llm"] if args.fake_llm else []),
        *(["--budget", str(args.budget)] if args.budget else []),
    ]
    demo = run_viva(viva, public_yamls=(DEFAULT_PUBLIC_DATA,), open_browser=not args.no_open)
    return _finish(demo, public_yamls=(DEFAULT_PUBLIC_DATA,), open_browser=not args.no_open)


def keep_run_gallery(shared: Path, manifest: dict[str, Any]) -> Path:
    """Copy the freshly drawn shared gallery to ``bbbc038_demo_<campaign_id>`` (the next 'real' run overwrites
    the shared folder; ``show`` finds the copy later). Returns the folder the page should embed."""
    target = run_gallery_dir(manifest.get("campaign_id"))
    if target is None:
        return shared
    try:
        shutil.copytree(shared, target, dirs_exist_ok=True)
    except OSError as e:
        print(f"[demo_ui] no per-run copy of the gallery ({type(e).__name__}); the page uses the shared one")
        return shared
    return target


def real_data_path(arg: str | None) -> Path:
    """The --data yaml as viva_demo.py will see it. viva_demo.py runs in the repository folder, so a relative
    path is resolved here (relative to the current folder, else to the repository) and passed on as an absolute
    path: the guard and the training then look at the same file. A path that names no file stays as given
    (an Ultralytics built-in name such as coco8-seg.yaml)."""
    if not arg:
        return DEFAULT_PUBLIC_DATA
    data = Path(arg).expanduser()
    if not data.is_file() and not data.is_absolute() and (ROOT / data).is_file():
        data = ROOT / data
    return data.resolve() if data.is_file() else data


def cmd_real(args: argparse.Namespace) -> int:
    data = real_data_path(args.data)
    try:
        key = public_data_name(data)
    except NotPublicData as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if key == "bbbc038" and not data.is_file():
        print(
            "the BBBC038 data yaml was not found; prepare it first: python scripts/prepare_bbbc038.py "
            "(default location ~/datasets/bbbc038/yolo_v1/data.yaml)",
            file=sys.stderr,
        )
        return 2
    if not data.is_file() and len(data.parts) != 1:  # only a bare built-in name may be missing locally
        print(
            "refused: the data yaml was not found (a missing file is allowed only as a bare name such as "
            "coco8-seg.yaml, an Ultralytics built-in)",
            file=sys.stderr,
        )
        return 2
    data_arg = str(data)
    public = (data,) if data.is_file() else (DEFAULT_PUBLIC_DATA,)
    viva = ["--real-train", "--data", data_arg, "--budget", str(args.budget or 150)]
    if args.device:
        viva += ["--device", args.device]
    demo = run_viva(viva, public_yamls=public, open_browser=not args.no_open)
    if demo.run_dir is None or demo.returncode != 0:
        return _finish(demo, public_yamls=public, open_browser=not args.no_open)
    sr = read_json(demo.run_dir / "search_result.json") or {}
    weights, cfg = sr.get("selected_weights_path"), sr.get("selected_config") or {}
    gallery = None
    if key != "bbbc038" or not weights:
        print("[demo_ui] no mask gallery: it is drawn for the BBBC038 data with a selected checkpoint only")
    else:
        render_run(
            demo.run_dir,
            console=demo.console,
            public_yamls=public,
            live=True,
            phase_note="search finished; drawing the mask gallery ...",
        )
        import yaml

        root = dataset_root(data, yaml.safe_load(data.read_text(encoding="utf-8")) or {})
        viz = [
            sys.executable,
            str(VISUALIZE),
            "--dataset",
            str(root),
            "--split",
            "val",
            "--weights",
            f"agent_best={weights}",
            "--imgsz-for",
            f"agent_best={cfg.get('imgsz', 320)}",
            "--n",
            "8",
            "--seed",
            "0",
            "--extremes",
            "1",
            "--out",
            str(DEFAULT_GALLERY),
        ]
        print(
            "[demo_ui] drawing the masks of the best checkpoint (scripts/visualize_predictions.py) ...",
            flush=True,
        )
        rc = subprocess.run(viz, cwd=ROOT).returncode
        if rc == 0:
            gallery = keep_run_gallery(DEFAULT_GALLERY, (read_json(demo.run_dir / "manifest.json") or {}))
            print(f"[demo_ui] gallery: {scrub(gallery / 'index.html')}")
        else:
            print(f"[demo_ui] visualize_predictions.py failed (exit {rc}); the page has no gallery")
    return _finish(demo, public_yamls=public, open_browser=not args.no_open, gallery=gallery)


def cmd_index(args: argparse.Namespace) -> int:
    campaigns = Path(args.campaigns).expanduser() if args.campaigns else CAMPAIGNS
    if not campaigns.is_dir():
        print("no campaigns folder found", file=sys.stderr)
        return 1
    public = [DEFAULT_PUBLIC_DATA, *([Path(args.data)] if args.data else [])]
    index, entries, written = build_index(campaigns, public_yamls=public)
    c = index_counts(entries)
    print(f"index: {rel_to_repo(index)}")
    print(
        f"  main_v1: {c['main']} runs | overnight: {c['overnight']} | public BBBC038: {c['public']} "
        f"({c['public_with_masks']} with masks) | synthetic: {c['synthetic']} ({c['synthetic_shown']} listed)"
        + (f" | other viva (data not public): {c['private_viva']}" if c["private_viva"] else "")
    )
    kept = sum(e.active and e.error is None and (e.run_dir / PAGE_NAME).is_file() for e in entries)
    print(f"  run pages written: {written}" + (f" (left alone, still running: {kept})" if kept else ""))
    if c["errors"]:
        print(f"  could not be read or rendered (listed without a link): {c['errors']}")
    if not _open(index, not args.no_open):
        print(f"the browser could not be opened: open {rel_to_repo(index)} by hand", file=sys.stderr)
        return 3  # the launcher's '|| exit 1' then does not claim it opened
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="render an existing run")
    s.add_argument("run_dir", type=Path, help="campaigns/viva_X or its llm_reflection/r0 folder")
    s.add_argument("--gallery", help="public mask gallery folder (bbbc038/coco8 only) to embed")
    s.add_argument(
        "--data", help=f"public data yaml to recognise the run's data (default {DEFAULT_PUBLIC_DATA.name})"
    )
    s.add_argument("--no-open", action="store_true", help="do not open the browser")
    s.set_defaults(func=cmd_show)
    q = sub.add_parser("quick", help="MockTrainer demo (SYNTHETIC scores) with the live page")
    q.add_argument("--fake-llm", action="store_true", help="scripted stand-in instead of Ollama")
    q.add_argument("--budget", type=float, help="GPU seconds (default 900)")
    q.add_argument("--no-open", action="store_true")
    q.set_defaults(func=cmd_quick)
    r = sub.add_parser("real", help="real short training on public BBBC038 + mask gallery")
    r.add_argument("--data", help="public data yaml (default ~/datasets/bbbc038/yolo_v1/data.yaml)")
    r.add_argument("--budget", type=float, default=150, help="GPU seconds (default 150)")
    r.add_argument("--device", help="0, mps or cpu (default: auto)")
    r.add_argument("--no-open", action="store_true")
    r.set_defaults(func=cmd_real)
    i = sub.add_parser("index", help="render every run's page and campaigns/index.html (all runs)")
    i.add_argument("--campaigns", help="campaigns folder (default: the repository's campaigns/)")
    i.add_argument(
        "--data", help=f"public data yaml to recognise the runs' data (default {DEFAULT_PUBLIC_DATA.name})"
    )
    i.add_argument("--no-open", action="store_true", help="do not open the browser")
    i.set_defaults(func=cmd_index)
    return ap


def main(argv: list[str] | None = None) -> int:
    try:  # a Windows console may not encode every character of an LLM reply
        sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
