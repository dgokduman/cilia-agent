"""A deterministic stand-in for the LLM: tests, dry runs of a whole campaign, the viva demo without Ollama.

It plays the real protocol through ``FakeLLMClient``: on a new decision it calls check_config for a
candidate, after the tool result it calls run_trial with that candidate, and after a trial it writes a short
lesson. It reads only the text the real model would see (state, tool-result and reflection messages), so
the whole agent stack - prompts, parser, tools, memory, transcript - runs unchanged.

Its choices are NOT intelligent: candidates are the untried configurations in a fixed shuffled order.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np

from ..core.space import DIM_ORDER, SearchSpace
from ..core.types import TrialConfig
from .llm_client import FakeLLMClient
from .prompts import HISTORY_HEADER, REFLECTION_PREFIX, TOOL_RESULT_PREFIX


def tried_keys(state_text: str, space: SearchSpace) -> set[str]:
    """Config keys of the trials listed in the HISTORY table of a state message."""
    keys: set[str] = set()
    lines = state_text.splitlines()
    if HISTORY_HEADER not in lines:
        return keys
    for line in lines[lines.index(HISTORY_HEADER) + 1 :]:
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 6:
            break  # end of the table ("Best so far: ...")
        cfg, _ = space.validate(dict(zip(DIM_ORDER, cells[1:6], strict=True)))
        if cfg is not None:
            keys.add(cfg.key())
    return keys


def _reply(action: str, config: TrialConfig | dict | None = None, **plan: object) -> str:
    cfg = config.model_dump() if isinstance(config, TrialConfig) else config
    return json.dumps(
        {
            "reasoning": f"scripted policy: {action}",
            "action": action,
            "config": cfg,
            "trial_id": None,
            "hypothesis": plan.get("hypothesis"),
            "expected_effect": plan.get("expected_effect"),
            "expected_val_map": plan.get("expected_val_map"),
        }
    )


def scripted_policy(space: SearchSpace, seed: int = 0) -> Callable[[list[dict[str, str]]], str]:
    """A function messages -> reply content, usable as a FakeLLMClient script item."""
    configs = list(space.all_configs())
    order = [configs[i] for i in np.random.default_rng(seed).permutation(len(configs))]

    def policy(messages: list[dict[str, str]]) -> str:
        last = messages[-1]["content"]
        if last.startswith(REFLECTION_PREFIX):  # "REFLECTION on trial t03 (...)"
            trial = last.split()[3]
            lesson = f"{trial} is now a reference point; compare the next configuration with it."
            return json.dumps({"lesson": lesson, "hypothesis_supported": "unclear"})
        if last.startswith(TOOL_RESULT_PREFIX):  # the previous reply was our check_config
            cfg = json.loads(messages[-2]["content"])["config"]
            return _reply(
                "run_trial",
                cfg,
                hypothesis="This untried configuration should score close to the best trial so far.",
                expected_effect="similar score to the best earlier trial",
                expected_val_map=0.3,
            )
        tried = tried_keys(messages[1]["content"], space)  # state message (also after a repair request)
        candidate = next((c for c in order if c.key() not in tried), None)
        if candidate is None:
            return _reply("stop")
        return _reply("check_config", candidate)

    return policy


def scripted_client(space: SearchSpace, *, seed: int = 0, max_calls: int = 100_000) -> FakeLLMClient:
    """FakeLLMClient whose every call is answered by ``scripted_policy`` (one client can serve many runs)."""
    return FakeLLMClient([scripted_policy(space, seed)] * max_calls)
