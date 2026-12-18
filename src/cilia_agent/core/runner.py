"""The ONE search loop used by every method. Fairness (same trainer, same budget rules, same seeds, same
validation, same selection) is enforced here rather than inside each searcher."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .budget import BudgetLedger
from .protocols import ProposalFailed, Searcher, Trainer
from .space import SearchSpace
from .store import append_jsonl, write_json
from .types import BudgetEntry, Proposal, SearchResult, TrialConfig, TrialRecord, TrialStatus


def trial_seed(seed_base: int, repeat: int, trial_index: int) -> int:
    """Paired across methods: trial k of repeat r gets the same training seed in every method."""
    return seed_base * (repeat + 1) + trial_index


def sampler_seed(seed_base: int, repeat: int) -> int:
    return seed_base * (repeat + 1)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def select_best(records: Sequence[TrialRecord]) -> TrialRecord | None:
    """argmax validation mask mAP50-95 over scored trials.
    Ties: higher val mAP50, then lower GPU seconds, then earlier trial."""
    scored = [r for r in records if r.scored]
    if not scored:
        return None
    return min(
        scored,
        key=lambda r: (
            -(r.result.val_mask_map50_95 or 0.0),
            -(r.result.val_mask_map50 or 0.0),
            r.result.gpu_seconds,
            r.trial_index,
        ),
    )


def _notify_rejected(searcher: Searcher, proposal: Proposal, errors: list[str]) -> None:
    hook = getattr(searcher, "on_rejected", None)
    if callable(hook):
        hook(proposal, errors)


def run_search(
    searcher: Searcher,
    trainer: Trainer,
    space: SearchSpace,
    ledger: BudgetLedger,
    *,
    campaign_id: str,
    method: str,
    repeat: int,
    seed_base: int,
    out_dir: Path,
    max_consecutive_failures: int = 3,
    max_rejections: int = 25,
    on_trial: Callable[[TrialRecord], None] | None = None,
) -> SearchResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    events = out_dir / "events.jsonl"
    history: list[TrialRecord] = []
    seen: set[str] = set()
    consecutive_failures = 0
    stop_reason = "budget_exhausted"
    trial_index = 0
    t0 = time.monotonic()

    while ledger.can_start():
        if ledger.n_rejected >= max_rejections:
            stop_reason = "rejection_limit"
            break
        t_trial = time.monotonic()
        started_at = _now()
        try:
            proposal = searcher.propose(tuple(history), ledger.snapshot())
        except ProposalFailed as e:  # no GPU charged
            ledger.add_llm(e.llm)
            ledger.record_rejection(f"proposal_failed: {e.reason}")
            append_jsonl(
                events, {"t": _now(), "event": "proposal_failed", "reason": e.reason, "rejected": e.rejected}
            )
            consecutive_failures += 1
            if consecutive_failures >= max_consecutive_failures:
                stop_reason = "proposal_failures"
                break
            continue
        if proposal is None:
            stop_usage = getattr(searcher, "last_stop_usage", None)  # LLM calls of the stop decision
            if stop_usage is not None:
                ledger.add_llm(stop_usage)
            stop_reason = "searcher_stop"
            append_jsonl(events, {"t": _now(), "event": "searcher_stop"})
            break
        consecutive_failures = 0

        cfg, errors = space.validate(proposal.config.model_dump())  # same defensive layer for all methods
        if cfg is not None and cfg.key() in seen:
            errors = [f"duplicate configuration {cfg.short()} was already trained in this search"]
            cfg = None
        if cfg is None:
            ledger.add_llm(proposal.llm)
            ledger.record_rejection("; ".join(errors))
            append_jsonl(
                events,
                {"t": _now(), "event": "rejected", "config": proposal.config.model_dump(), "errors": errors},
            )
            _notify_rejected(searcher, proposal, errors)
            continue

        trial_id = f"{method}-r{repeat}-t{trial_index:02d}"
        granted = ledger.grant()
        seed = trial_seed(seed_base, repeat, trial_index)
        result = trainer.run_trial(cfg, granted, seed, trial_dir=out_dir / "trials" / trial_id)
        entry = ledger.charge(trial_id, result.gpu_seconds, granted)
        record = TrialRecord(
            campaign_id=campaign_id,
            method=method,
            repeat=repeat,
            trial_index=trial_index,
            trial_id=trial_id,
            seed=seed,
            trainer_kind=trainer.kind,
            config=cfg,
            plan=proposal.plan,
            result=result,
            budget=entry,
            llm=proposal.llm,
            proposal_attempts=proposal.attempts,
            started_at=started_at,
            ended_at=_now(),
            wall_seconds=0.0,
        )
        feedback = searcher.observe(record)
        record = record.model_copy(
            update={
                "reflection": feedback.reflection,
                "hypothesis_supported": feedback.hypothesis_supported,
                "llm": proposal.llm + feedback.llm,
                "ended_at": _now(),
                "wall_seconds": round(time.monotonic() - t_trial, 3),
            }
        )
        ledger.add_llm(record.llm)
        append_jsonl(out_dir / "trials.jsonl", record)
        history.append(record)
        seen.add(cfg.key())
        trial_index += 1
        if on_trial:
            on_trial(record)

    best = select_best(history)
    n_scored = sum(r.scored for r in history)
    summary = SearchResult(
        campaign_id=campaign_id,
        method=method,
        repeat=repeat,
        sampler_seed=sampler_seed(seed_base, repeat),
        selected_trial_id=best.trial_id if best else None,
        selected_config=best.config if best else None,
        selected_val_mask_map50_95=best.result.val_mask_map50_95 if best else None,
        selected_weights_path=best.result.weights_path if best else None,
        selected_weights_sha256=best.result.weights_sha256 if best else None,
        n_trials=len(history),
        n_scored=n_scored,
        n_failed=len(history) - n_scored,
        n_rejected=ledger.n_rejected,
        gpu_seconds_used=ledger.spent,
        overrun_seconds=ledger.overrun,
        llm=ledger.llm,
        wall_seconds=round(time.monotonic() - t0, 3),
        stop_reason=stop_reason,
    )
    write_json(out_dir / "ledger.json", ledger.to_json())
    write_json(out_dir / "search_result.json", summary)
    return summary


def run_fixed(
    trainer: Trainer,
    config: TrialConfig,
    *,
    campaign_id: str,
    method: str,
    repeat: int,
    seed: int,
    out_dir: Path,
    cap_seconds: float,
    overrides: dict[str, Any] | None = None,
) -> TrialRecord:
    """Fixed reference configuration (no search, not part of the search budget)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    started_at = _now()
    trial_id = f"{method}-r{repeat}-t00"
    result = trainer.run_trial(
        config, cap_seconds, seed, trial_dir=out_dir / "trials" / trial_id, overrides=overrides
    )
    record = TrialRecord(
        campaign_id=campaign_id,
        method=method,
        repeat=repeat,
        trial_index=0,
        trial_id=trial_id,
        seed=seed,
        trainer_kind=trainer.kind,
        config=config,
        result=result,
        budget=BudgetEntry(
            total_gpu_seconds=cap_seconds,
            granted_gpu_seconds=cap_seconds,
            charged_gpu_seconds=result.gpu_seconds,
            remaining_before=cap_seconds,
            remaining_after=max(0.0, cap_seconds - result.gpu_seconds),
            overrun_seconds=max(0.0, result.gpu_seconds - cap_seconds),
        ),
        started_at=started_at,
        ended_at=_now(),
        wall_seconds=round(time.monotonic() - t0, 3),
    )
    append_jsonl(out_dir / "trials.jsonl", record)
    ok = record.result.status in (TrialStatus.COMPLETED, TrialStatus.TRUNCATED)
    write_json(
        out_dir / "search_result.json",
        SearchResult(
            campaign_id=campaign_id,
            method=method,
            repeat=repeat,
            sampler_seed=seed,
            selected_trial_id=trial_id if ok else None,
            selected_config=config if ok else None,
            selected_val_mask_map50_95=result.val_mask_map50_95,
            selected_weights_path=result.weights_path,
            selected_weights_sha256=result.weights_sha256,
            n_trials=1,
            n_scored=int(ok),
            n_failed=int(not ok),
            n_rejected=0,
            gpu_seconds_used=result.gpu_seconds,
            overrun_seconds=record.budget.overrun_seconds,
            llm=record.llm,
            wall_seconds=record.wall_seconds,
            stop_reason="searcher_stop",
        ),
    )
    return record
