"""Random search baseline: uniform sampling WITHOUT replacement over the discrete search space.

Sampling without replacement matters on a 108-cell grid: with replacement, a 10-trial search would waste a
trial on a duplicate fairly often, and the runner would reject it, which is not what "random search" means.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..core.space import SearchSpace
from ..core.types import BudgetSnapshot, Feedback, Proposal, TrialRecord


class RandomSearcher:
    method = "random"

    def __init__(self, space: SearchSpace, *, seed: int) -> None:
        self.space = space
        self.rng = np.random.default_rng(seed)
        self._all = list(space.all_configs())  # fixed enumeration order -> deterministic given the seed
        self.rejected: list[dict[str, Any]] = []

    def propose(self, history: Sequence[TrialRecord], budget: BudgetSnapshot) -> Proposal | None:
        tried = {r.config.key() for r in history}
        untried = [c for c in self._all if c.key() not in tried]
        if not untried:
            return None
        return Proposal(config=untried[int(self.rng.integers(len(untried)))])

    def observe(self, record: TrialRecord) -> Feedback:
        return Feedback()

    def on_rejected(self, proposal: Proposal, errors: list[str]) -> None:
        """Only recorded; a config drawn from the space and not in history should never be rejected."""
        self.rejected.append({"config": proposal.config.model_dump(), "errors": list(errors)})
