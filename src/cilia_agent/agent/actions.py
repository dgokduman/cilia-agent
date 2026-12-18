"""The agent's action protocol: a JSON schema for constrained decoding and a strict parser.

Why a ReAct-style JSON object instead of native tool calling: in Ollama 0.40.21 the arguments of native tool
calls are not schema-constrained, and ``tools`` together with ``format`` yields no tool calls at all. With
``format=<schema>`` the decoder can only emit allowed keys and, for the config, only values that exist in
the search space. The parser below still re-checks everything, because (a) the fake client in tests is not
constrained and (b) some rules (duplicates, an existing trial id, the [0, 1] range) are not expressed in the
schema.

Every key is required and keys that do not apply are ``null``; a fixed shape is easier for a small model
than optional keys. Nullability is written as ``anyOf: [<schema>, {"type": "null"}]``. Verified live on
Ollama 0.40.21: anyOf and type arrays (["object", "null"]) are both accepted; enum values are enforced
(out-of-space values requested in the prompt were replaced by allowed ones); ``minimum``/``maximum`` on
numbers are NOT enforced (hence the range check in the parser); ``maxLength`` on strings IS enforced, so
free-text fields get a generous cap that only stops a run-away generation (the prompt asks for much shorter
text).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.space import DIM_ORDER, SearchSpace
from ..core.types import Plan, TrialConfig, TrialRecord
from .tools import duplicate_of, find_trial, llm_trial_id

ACTIONS: tuple[str, ...] = ("check_config", "get_trial_curve", "run_trial", "stop")
SUPPORT_VALUES: tuple[str, ...] = ("yes", "no", "unclear")
MAX_CHARS = {"reasoning": 400, "hypothesis": 300, "expected_effect": 200}


@dataclass(frozen=True)
class Action:
    name: str
    reasoning: str = ""
    raw_config: dict[str, Any] | None = None  # check_config: passed to the tool unvalidated
    config: TrialConfig | None = None  # run_trial: validated, in-space, not a duplicate
    trial_id: str | None = None  # get_trial_curve: an existing LLM-facing trial id
    plan: Plan | None = None  # run_trial only


# --- schemas -----------------------------------------------------------------------------------------------
def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _enum(values: Sequence[Any]) -> dict[str, Any]:
    """Numeric dimensions become numeric enums, so the model emits 640, not "640"."""
    if all(isinstance(v, str) for v in values):
        return {"type": "string", "enum": list(values)}
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return {"type": "integer", "enum": list(values)}
    return {"type": "number", "enum": [float(v) for v in values]}


def config_schema(space: SearchSpace) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {dim: _enum(space.dimensions[dim]) for dim in DIM_ORDER},
        "required": list(DIM_ORDER),
        "additionalProperties": False,
    }


def action_schema(space: SearchSpace) -> dict[str, Any]:
    """Key order matters: the decoder writes keys in this order, so the short reasoning comes first."""
    properties = {
        "reasoning": {"type": "string", "maxLength": MAX_CHARS["reasoning"]},
        "action": {"type": "string", "enum": list(ACTIONS)},
        "config": _nullable(config_schema(space)),
        "trial_id": _nullable({"type": "string", "maxLength": 20}),
        "hypothesis": _nullable({"type": "string", "maxLength": MAX_CHARS["hypothesis"]}),
        "expected_effect": _nullable({"type": "string", "maxLength": MAX_CHARS["expected_effect"]}),
        "expected_val_map": _nullable({"type": "number"}),
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def reflection_schema(lesson_max_chars: int = 280) -> dict[str, Any]:
    properties = {
        "lesson": {"type": "string", "maxLength": lesson_max_chars},
        "hypothesis_supported": {"type": "string", "enum": list(SUPPORT_VALUES)},
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# --- parsers -----------------------------------------------------------------------------------------------
def load_json_object(content: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        return None, [
            f"reply is not valid JSON ({e.msg} at character {e.pos}); reply with exactly one JSON object"
        ]
    if not isinstance(data, dict):
        return None, ["reply must be one JSON object, not a list or a bare value"]
    return data, []


def parse_action(
    content: str, space: SearchSpace, history: Sequence[TrialRecord]
) -> tuple[Action | None, list[str]]:
    """Return (action, []) or (None, errors). Errors are written for the model to read and fix."""
    data, errors = load_json_object(content)
    if data is None:
        return None, errors
    name = data.get("action")
    if name not in ACTIONS:
        return None, [f"action={name!r} is unknown; choose one of {list(ACTIONS)}"]
    reasoning = str(data.get("reasoning") or "").strip()

    if name == "stop":
        return Action(name, reasoning), []

    if name == "get_trial_curve":
        trial_id = data.get("trial_id")
        if not isinstance(trial_id, str) or find_trial(trial_id, history) is None:
            existing = [llm_trial_id(r) for r in history] or "none yet"
            return None, [
                f"trial_id={trial_id!r} is not a trial of this search; existing trial ids: {existing}"
            ]
        return Action(name, reasoning, trial_id=trial_id.strip()), []

    raw_config = data.get("config")
    if not isinstance(raw_config, dict):
        return None, [f"action '{name}' needs 'config' as an object with keys {list(DIM_ORDER)}"]
    if name == "check_config":  # validity is the tool's answer, not a protocol error
        return Action(name, reasoning, raw_config=raw_config), []

    # run_trial: everything must be right before GPU time is spent
    cfg, errors = space.validate(raw_config)
    if cfg is not None:
        dup = duplicate_of(cfg, history)
        if dup is not None:
            errors.append(
                f"configuration {cfg.short()} was already trained as {dup}; change at least one value"
            )
    texts = {}
    for key in ("hypothesis", "expected_effect"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"run_trial needs a non-empty '{key}' string")
        else:
            texts[key] = value.strip()
    expected = data.get("expected_val_map")
    if isinstance(expected, bool) or not isinstance(expected, int | float) or not 0.0 <= expected <= 1.0:
        errors.append(
            f"expected_val_map={expected!r} is invalid; run_trial needs your predicted validation mask "
            "mAP50-95 as a number between 0 and 1"
        )
    if errors:
        return None, errors
    plan = Plan(
        hypothesis=texts["hypothesis"],
        expected_effect=texts["expected_effect"],
        expected_val_map=float(expected),
    )
    return Action(name, reasoning, raw_config=raw_config, config=cfg, plan=plan), []


def parse_reflection(content: str) -> tuple[str | None, str | None, list[str]]:
    """Return (lesson, hypothesis_supported, errors)."""
    data, errors = load_json_object(content)
    if data is None:
        return None, None, errors
    lesson = data.get("lesson")
    supported = data.get("hypothesis_supported")
    if not isinstance(lesson, str) or not lesson.strip():
        errors.append("'lesson' must be a non-empty string")
    if supported not in SUPPORT_VALUES:
        errors.append(f"'hypothesis_supported' must be one of {list(SUPPORT_VALUES)}")
    if errors:
        return None, None, errors
    return lesson.strip(), supported, []
