"""Protocols every trainer and searcher implements."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .types import BudgetSnapshot, Feedback, LLMUsage, Proposal, TrainResult, TrialConfig, TrialRecord


@runtime_checkable
class Trainer(Protocol):
    kind: str

    def run_trial(
        self,
        config: TrialConfig,
        max_gpu_seconds: float,
        seed: int,
        *,
        trial_dir: Path,
        overrides: dict[str, Any] | None = None,
    ) -> TrainResult:
        """Train one configuration. Must stop by itself once ``max_gpu_seconds`` is reached."""
        ...


@runtime_checkable
class Searcher(Protocol):
    method: str

    def propose(self, history: Sequence[TrialRecord], budget: BudgetSnapshot) -> Proposal | None:
        """Return the next configuration, or None to stop. ``history`` holds only this run's records."""
        ...

    def observe(self, record: TrialRecord) -> Feedback:
        """Receive the finished trial. The reflection agent writes its lesson here."""
        ...


class ProposalFailed(Exception):
    """The searcher produced no valid proposal after its repairs. No GPU time is charged."""

    def __init__(
        self, reason: str, rejected: list[dict[str, Any]] | None = None, llm: LLMUsage | None = None
    ):
        super().__init__(reason)
        self.reason = reason
        self.rejected = rejected or []
        self.llm = llm or LLMUsage()
