"""GPU-time budget ledger. The same rules apply to every search method."""

from __future__ import annotations

from typing import Any

from .types import BudgetEntry, BudgetSnapshot, LLMUsage


class BudgetExhausted(Exception):
    pass


class BudgetLedger:
    """Tracks GPU seconds per search.

    Rules (pre-registered):
    - every trial is granted the whole remaining budget (``grant = remaining``); the trainer soft-stops itself
      before exceeding it, and is hard-killed at grant + margin;
    - failed trials are charged their real GPU time;
    - the search ends when ``remaining < min_trial_seconds``;
    - LLM time is tracked separately and never charged to the GPU budget.
    """

    def __init__(self, total_gpu_seconds: float, *, min_trial_seconds: float):
        if total_gpu_seconds <= 0 or min_trial_seconds <= 0:
            raise ValueError("budget and min_trial must be positive")
        self.total = float(total_gpu_seconds)
        self.min_trial = float(min_trial_seconds)
        self._spent = 0.0
        self._overrun = 0.0
        self._charged: set[str] = set()
        self.n_trials = 0
        self.n_rejected = 0
        self.rejections: list[str] = []
        self.llm = LLMUsage()

    @property
    def spent(self) -> float:
        return self._spent

    @property
    def remaining(self) -> float:
        return max(0.0, self.total - self._spent)

    @property
    def overrun(self) -> float:
        return self._overrun

    def can_start(self) -> bool:
        return self.remaining >= self.min_trial

    def grant(self) -> float:
        if not self.can_start():
            raise BudgetExhausted(f"remaining {self.remaining:.0f}s < min_trial {self.min_trial:.0f}s")
        return self.remaining

    def charge(self, trial_id: str, gpu_seconds: float, granted: float) -> BudgetEntry:
        if trial_id in self._charged:
            raise ValueError(f"trial {trial_id} charged twice")
        if gpu_seconds < 0:
            raise ValueError("negative gpu_seconds")
        before = self.remaining
        self._spent += gpu_seconds
        over = max(0.0, gpu_seconds - granted)
        self._overrun += over
        self._charged.add(trial_id)
        self.n_trials += 1
        return BudgetEntry(
            total_gpu_seconds=self.total,
            granted_gpu_seconds=granted,
            charged_gpu_seconds=gpu_seconds,
            remaining_before=before,
            remaining_after=self.remaining,
            overrun_seconds=over,
        )

    def record_rejection(self, reason: str) -> None:
        self.n_rejected += 1
        self.rejections.append(reason)

    def add_llm(self, usage: LLMUsage) -> None:
        self.llm = self.llm + usage

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            total=self.total,
            spent=self._spent,
            remaining=self.remaining,
            min_trial=self.min_trial,
            n_trials=self.n_trials,
            n_rejected=self.n_rejected,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "spent": self._spent,
            "remaining": self.remaining,
            "overrun": self._overrun,
            "min_trial": self.min_trial,
            "n_trials": self.n_trials,
            "n_rejected": self.n_rejected,
            "rejections": self.rejections,
            "llm": self.llm.model_dump(),
        }
