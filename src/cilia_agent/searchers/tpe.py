"""TPE baseline: Optuna's Tree-structured Parzen Estimator driven through ask/tell over the shared grid.

Behaviour verified in the installed optuna 5.1.0 source:
- ``TPESampler(multivariate=True)`` no longer emits an ExperimentalWarning (only ``group=True`` does); we
  still filter that warning in case another version is installed;
- ``constant_liar`` defaults to True but only penalises RUNNING trials other than the one being sampled.
  We keep exactly one trial open at a time, so it has no effect here;
- ``study.enqueue_trial(params)`` followed by ``study.ask(distributions)`` returns a trial with exactly
  those params (``Trial._suggest`` prefers ``fixed_params`` over the sampler).

Duplicates: TPE samples with replacement, but the runner rejects configs that were already trained. When
Optuna suggests a duplicate we immediately tell it the outcome of the earlier trial (its value, or FAIL)
and ask again. After ``max_duplicate_asks`` duplicates in a row we fall back to a seeded random untried
config, enqueued into the study, so Optuna's history still matches what was actually trained.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import optuna
from optuna.distributions import CategoricalDistribution
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.trial import Trial, TrialState

from ..core.space import SearchSpace
from ..core.types import BudgetSnapshot, Feedback, Proposal, TrialConfig, TrialRecord


class TPESearcher:
    method = "tpe"
    max_duplicate_asks = 100  # tests set it to 0 on an instance to exercise the fallback path

    def __init__(
        self, space: SearchSpace, *, seed: int, n_startup_trials: int = 3, multivariate: bool = True
    ) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.space = space
        self.rng = np.random.default_rng(seed)  # only used by the duplicate fallback
        # one categorical per dimension, choices in yaml order (a categorical has no notion of order anyway)
        self.distributions = {
            name: CategoricalDistribution(list(values)) for name, values in space.dimensions.items()
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ExperimentalWarning)
            sampler = TPESampler(seed=seed, n_startup_trials=n_startup_trials, multivariate=multivariate)
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self._pending: Trial | None = None
        self._pending_key: str | None = None
        self.n_duplicates = 0  # diagnostics: suggestions answered from history
        self.n_fallbacks = 0
        self.rejected: list[dict[str, Any]] = []

    def propose(self, history: Sequence[TrialRecord], budget: BudgetSnapshot) -> Proposal | None:
        if self._pending is not None:  # the runner always observes or rejects; never leave a trial open
            self._finish(None)
        outcomes = {r.config.key(): (r.result.val_mask_map50_95 if r.scored else None) for r in history}
        untried = [c for c in self.space.all_configs() if c.key() not in outcomes]
        if not untried:
            return None

        for _ in range(self.max_duplicate_asks):
            trial = self.study.ask(self.distributions)
            cfg = TrialConfig(**trial.params)
            if cfg.key() not in outcomes:
                return self._open(trial, cfg)
            self._tell(trial, outcomes[cfg.key()])  # same outcome as the earlier trial, then ask again
            self.n_duplicates += 1

        cfg = untried[int(self.rng.integers(len(untried)))]
        self.study.enqueue_trial(cfg.model_dump())
        self.n_fallbacks += 1
        return self._open(self.study.ask(self.distributions), cfg)

    def observe(self, record: TrialRecord) -> Feedback:
        if self._pending is None or record.config.key() != self._pending_key:
            raise RuntimeError("observe() does not match the pending TPE trial")
        self._finish(record.result.val_mask_map50_95 if record.scored else None)
        return Feedback()

    def on_rejected(self, proposal: Proposal, errors: list[str]) -> None:
        """The runner refused the config, so nothing was trained: tell Optuna the trial failed."""
        self.rejected.append({"config": proposal.config.model_dump(), "errors": list(errors)})
        if self._pending is not None:
            self._finish(None)

    def _open(self, trial: Trial, cfg: TrialConfig) -> Proposal:
        self._pending, self._pending_key = trial, cfg.key()
        return Proposal(config=cfg)

    def _finish(self, value: float | None) -> None:
        assert self._pending is not None
        self._tell(self._pending, value)
        self._pending, self._pending_key = None, None

    def _tell(self, trial: Trial, value: float | None) -> None:
        """A scored trial (completed or truncated) reports its value; anything else is FAIL, which TPE ignores."""
        if value is None:
            self.study.tell(trial, state=TrialState.FAIL)
        else:
            self.study.tell(trial, value)
