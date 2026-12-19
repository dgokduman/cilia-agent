"""The LLM agent as a Searcher: plans one trial per ``propose`` call and (optionally) reflects in ``observe``.

One decision = a short fresh conversation [system, state, (assistant, tool result | repair request)*]:
- check_config / get_trial_curve -> the tool result goes back as a user message and the loop continues;
- an unparsable reply, an out-of-space or duplicate config, or a missing plan field -> a repair request
  with the exact errors (more than ``max_repairs`` -> ProposalFailed, no GPU charged);
- run_trial -> Proposal with the plan; stop -> None.

Each decision starts from scratch (no chat history across trials). The state message carries the numeric
history table and the cost estimates, identical in both variants. The variants differ only in the
reflection itself: ``llm_reflection`` makes one reflection call after each trial, its system prompt has
``REFLECTION_NOTE`` and its state message has the LESSONS section; the reflection's self-assessed
``hypothesis_supported`` is stored in TrialRecord for the analysis but never shown to the planner. (The
per-call seed counter also advances on reflection calls, so later decision seeds differ between variants.)
That makes ``llm_reflection`` vs ``llm_no_reflection`` a clean ablation of reflection.

A failed reflection (LLM error or unusable reply) never ends the search: it is recorded in the transcript
entry (kind "reflection", ``error`` set) and counted in ``n_reflection_failures``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..core.protocols import ProposalFailed
from ..core.space import SearchSpace
from ..core.types import BudgetSnapshot, Feedback, LLMUsage, Proposal, TrialRecord
from .actions import action_schema, load_json_object, parse_action, parse_reflection, reflection_schema
from .cost_model import CostModel
from .llm_client import ChatClient, LLMError, LLMResponse
from .memory import LessonMemory
from .prompts import (
    clean_task_description,
    curve_nudge_message,
    diagnostics_section,
    reflection_message,
    repair_message,
    state_message,
    system_prompt,
    tool_result_message,
)
from .tools import check_config, cost_overview, get_trial_curve, llm_trial_id


def _raw(content: str) -> dict[str, Any]:
    """The model's reply for Proposal.rejected / events.jsonl (parsed if possible, else a short excerpt)."""
    data, _ = load_json_object(content)
    return data if data is not None else {"content": content[:500]}


class LLMSearcher:
    def __init__(
        self,
        space: SearchSpace,
        client: ChatClient,
        *,
        reflection: bool,
        seed: int,
        cost_model: CostModel | None = None,
        max_turns: int = 6,
        max_repairs: int = 2,
        memory_max_lessons: int = 8,
        lesson_max_chars: int = 280,
        task_description: str | None = None,
        diagnostics_in_state: bool = False,
        require_curve_before_run: bool = False,
    ):
        """``task_description``: the dataset/task sentence of the system prompt (campaign.yaml
        ``llm.task_description``); None -> the default cilia text (prompts.DEFAULT_TASK_DESCRIPTION).
        ``diagnostics_in_state`` / ``require_curve_before_run``: the exploratory extension (both False = the v1
        agent): a numeric DIAGNOSTICS section in the state message, and one nudge per decision to call
        get_trial_curve before run_trial (accepted anyway if the model insists; never a repair)."""
        self.space = space
        self.client = client
        self.reflection = reflection
        self.method = "llm_reflection" if reflection else "llm_no_reflection"
        self.seed = int(seed)
        self.cost_model = cost_model or CostModel.from_pilot(None)
        self.max_turns = max_turns
        self.max_repairs = max_repairs
        self.lesson_max_chars = lesson_max_chars
        # fresh memory per searcher instance = per search; never shared between repeats or methods
        self.memory = LessonMemory(memory_max_lessons, lesson_max_chars) if reflection else None
        self.transcript: list[dict[str, Any]] = []
        self.task_description = clean_task_description(task_description)
        self.diagnostics_in_state = bool(diagnostics_in_state)
        self.require_curve_before_run = bool(require_curve_before_run)
        self.n_curve_nudges = 0  # decisions in which run_trial came before any get_trial_curve call
        self._system = system_prompt(
            space, reflection=reflection, max_turns=max_turns, task_description=self.task_description
        )
        self._action_schema = action_schema(space)
        self._reflection_schema = reflection_schema(lesson_max_chars)
        self._runner_errors: list[str] = []  # set by on_rejected, shown in the next state message
        self._history: list[TrialRecord] = []  # last history seen in propose (has the reflection fields)
        self._n_calls = 0
        # usage of the decision that ended in ``stop`` (propose returned None); reset by every propose().
        # core.runner adds it to the ledger, because a stop produces no Proposal that could carry it.
        self.last_stop_usage: LLMUsage | None = None
        self.n_reflection_failures = 0  # LLM errors + unusable replies of reflection calls

    # --- LLM call with transcript ---------------------------------------------------------------------------
    def _chat(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, kind: str, trial_index: int
    ) -> LLMResponse:
        seed = self.seed + self._n_calls  # deterministic per call, differs between calls
        self._n_calls += 1
        entry: dict[str, Any] = {
            "kind": kind,
            "trial_index": trial_index,
            "messages_sent_count": len(messages),
            "seed": seed,
            "last_message": messages[-1]["content"],
        }
        try:
            resp = self.client.chat(messages, schema=schema, seed=seed)
        except Exception as e:  # LLMError texts never contain prompts; for anything else keep the type only
            error = str(e) if isinstance(e, LLMError) else f"unexpected {type(e).__name__}"
            self.transcript.append({**entry, "response_content": None, "usage": None, "error": error})
            raise
        self.transcript.append(
            {**entry, "response_content": resp.content, "usage": resp.usage.model_dump(), "error": None}
        )
        return resp

    # --- Searcher protocol ----------------------------------------------------------------------------------
    def propose(self, history: Sequence[TrialRecord], budget: BudgetSnapshot) -> Proposal | None:
        history = list(history)
        self._history = history
        self.last_stop_usage = None
        trial_index = len(history)
        lessons = self.memory.render() if self.memory is not None else None
        state = state_message(
            history,
            budget,
            lessons=lessons,
            rejection_errors=self._runner_errors,
            turns_left=self.max_turns,
            costs=cost_overview(self.space, history, budget, self.cost_model),
            diagnostics=diagnostics_section(history) if self.diagnostics_in_state else None,
        )
        messages = [{"role": "system", "content": self._system}, {"role": "user", "content": state}]
        usage = LLMUsage()
        rejected: list[dict[str, Any]] = []
        repairs = 0
        # the nudge applies only when there is a finished trial whose curve could be read
        curve_pending = self.require_curve_before_run and any(r.result.curve for r in history)

        for turn in range(self.max_turns):
            turns_left = self.max_turns - turn - 1  # calls still allowed after this one
            try:
                resp = self._chat(messages, self._action_schema, kind="decision", trial_index=trial_index)
            except LLMError as e:
                raise ProposalFailed(f"llm_error: {e}", rejected, usage) from e
            usage = usage + resp.usage
            messages.append({"role": "assistant", "content": resp.content})
            action, errors = parse_action(resp.content, self.space, history)

            if action is None:  # repair path
                is_json_object = load_json_object(resp.content)[0] is not None
                usage = usage + LLMUsage(invalid_actions=int(is_json_object))
                rejected.append({"raw": _raw(resp.content), "errors": errors})
                if repairs >= self.max_repairs:
                    raise ProposalFailed("max_repairs", rejected, usage)
                repairs += 1
                usage = usage + LLMUsage(repairs=1)
                messages.append({"role": "user", "content": repair_message(errors, turns_left)})
                continue

            if action.name == "stop":
                self._runner_errors = []
                self.last_stop_usage = usage
                return None
            if action.name == "run_trial" and curve_pending and turns_left >= 2:
                curve_pending = False  # once per decision; the next run_trial is accepted as it is
                self.n_curve_nudges += 1
                messages.append({"role": "user", "content": curve_nudge_message(history, turns_left)})
                continue
            if action.name == "run_trial":
                self._runner_errors = []
                assert action.config is not None  # guaranteed by parse_action
                return Proposal(
                    config=action.config, plan=action.plan, llm=usage, attempts=1 + repairs, rejected=rejected
                )
            if action.name == "check_config":
                assert action.raw_config is not None
                result = check_config(action.raw_config, self.space, history, budget, self.cost_model)
            else:  # get_trial_curve
                assert action.trial_id is not None
                curve_pending = False
                result = get_trial_curve(action.trial_id, history, extended=self.diagnostics_in_state)
            messages.append({"role": "user", "content": tool_result_message(action.name, result, turns_left)})

        raise ProposalFailed("max_turns", rejected, usage)

    def on_rejected(self, proposal: Proposal, errors: list[str]) -> None:
        """Called by core.runner when it rejects our proposal; the errors appear in the next state message."""
        self._runner_errors = list(errors)

    def observe(self, record: TrialRecord) -> Feedback:
        if self.memory is None:
            return Feedback()  # no-reflection ablation: zero LLM calls here
        history = [*self._history, record]
        user = reflection_message(
            record, history, lessons=self.memory.render(), lesson_max_chars=self.lesson_max_chars
        )
        messages = [{"role": "system", "content": self._system}, {"role": "user", "content": user}]
        try:
            resp = self._chat(
                messages, self._reflection_schema, kind="reflection", trial_index=record.trial_index
            )
        except Exception:  # a failed reflection must never end the search; _chat recorded the error
            self.n_reflection_failures += 1
            return Feedback()
        lesson, supported, errors = parse_reflection(resp.content)
        if lesson is None:
            self.n_reflection_failures += 1
            self.transcript[-1]["error"] = "invalid reflection reply: " + "; ".join(errors)
            return Feedback(llm=resp.usage + LLMUsage(invalid_actions=1))
        stored = self.memory.add(llm_trial_id(record), lesson)
        return Feedback(reflection=stored, hypothesis_supported=supported, llm=resp.usage)

    # --- artefacts ------------------------------------------------------------------------------------------
    def dump_transcript(self, path: str | Path) -> None:
        """Write the whole transcript as JSONL (overwrites; contains only text the LLM saw or wrote)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for entry in self.transcript:
                f.write(json.dumps(entry) + "\n")
