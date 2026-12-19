"""Shared data types (the interface contract). Changing a field here is a protocol change.

Design rules:
- ``TrialRecord`` has no test-set field and forbids extra keys, so test information cannot leak into the
  search history by accident.
- A score exists if and only if the trial status is ``completed`` or ``truncated`` (no fabricated scores).
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"

SEARCH_METHODS: tuple[str, ...] = ("llm_reflection", "llm_no_reflection", "random", "tpe")
REFERENCE_METHODS: tuple[str, ...] = ("ref_defaults", "ref_manual")
MethodName = Literal["llm_reflection", "llm_no_reflection", "random", "tpe", "ref_defaults", "ref_manual"]


class TrialStatus(str, Enum):  # noqa: UP042 (str, Enum semantics are part of the stored contract)
    COMPLETED = "completed"  # all requested epochs finished
    TRUNCATED = "truncated"  # soft-stopped at the GPU-time grant; best.pt re-validated -> score is valid
    FAILED_OOM = "failed_oom"
    FAILED_ERROR = "failed_error"
    TIMEOUT = "timeout"  # hard-killed, no usable weights


SCORED = frozenset({TrialStatus.COMPLETED, TrialStatus.TRUNCATED})


class TrialConfig(BaseModel):
    """Only the searchable knobs. Fixed training args live in configs/fixed_train_args.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    imgsz: int
    epochs: int
    lr0: float
    augmentation_profile: str

    def key(self) -> str:
        canon = f"{self.model}|{self.imgsz}|{self.epochs}|{self.lr0:.6g}|{self.augmentation_profile}"
        return hashlib.sha256(canon.encode()).hexdigest()[:12]

    def short(self) -> str:
        # yolov8n-seg -> "n" (the v1 labels, unchanged); other families keep their generation: yolo11s-seg -> "11s"
        name = self.model.replace("-seg", "")
        size = name[len("yolov8") :] if name.startswith("yolov8") else name.replace("yolo", "")
        return f"{size}/{self.imgsz}/{self.epochs}ep/lr{self.lr0:g}/{self.augmentation_profile}"


class Plan(BaseModel):
    """What an LLM agent states BEFORE a trial (hypothesis-driven planning)."""

    model_config = ConfigDict(extra="forbid")

    hypothesis: str
    expected_effect: str
    expected_val_map: float | None = None  # numeric prediction of val mask mAP50-95 (calibration analysis)


class LLMUsage(BaseModel):
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    wall_seconds: float = 0.0  # total_duration - load_duration, summed
    load_seconds: float = 0.0
    invalid_actions: int = 0  # schema-valid JSON whose content failed validation / unknown action
    repairs: int = 0

    def __add__(self, other: LLMUsage) -> LLMUsage:
        return LLMUsage(**{k: getattr(self, k) + getattr(other, k) for k in type(self).model_fields})


class Proposal(BaseModel):
    config: TrialConfig
    plan: Plan | None = None  # None for random / tpe / references
    llm: LLMUsage = Field(default_factory=LLMUsage)
    attempts: int = 1  # 1 + number of repairs
    rejected: list[dict[str, Any]] = Field(default_factory=list)  # [{"raw": {...}, "errors": [...]}]


class Feedback(BaseModel):
    """Returned by Searcher.observe(). Only the reflection agent fills ``reflection``."""

    reflection: str | None = None
    hypothesis_supported: Literal["yes", "no", "unclear"] | None = None
    llm: LLMUsage = Field(default_factory=LLMUsage)


class EpochPoint(BaseModel):
    epoch: int
    seconds: float  # seconds since the trainer spawned the worker (same clock as gpu_seconds)
    val_mask_map50_95: float | None = None
    val_mask_map50: float | None = None
    train_seg_loss: float | None = None
    val_seg_loss: float | None = None
    val_mask_precision: float | None = None  # recorded since the exploratory extension (older curves: None)
    val_mask_recall: float | None = None


class TrainResult(BaseModel):
    """Returned by a Trainer. Knows nothing about method, plan or budget."""

    model_config = ConfigDict(extra="forbid")

    status: TrialStatus
    gpu_seconds: float  # wall clock of the training subprocess incl. final re-validation
    epochs_completed: int = 0
    val_mask_map50_95: float | None = None  # SELECTION METRIC, from re-validated best.pt
    val_mask_map50: float | None = None
    val_box_map50_95: float | None = None  # diagnostic only; never used for selection
    curve: list[EpochPoint] = Field(default_factory=list)
    applied_args: dict[str, Any] = Field(default_factory=dict)  # kwargs actually passed to YOLO.train
    weights_path: str | None = None  # never sent to the LLM
    weights_sha256: str | None = None
    error: str | None = None  # "oom" | "timeout" | "exception:<Type>"; never sent to the LLM verbatim

    @model_validator(mode="after")
    def _no_fabricated_scores(self) -> TrainResult:
        if (self.status in SCORED) != (self.val_mask_map50_95 is not None):
            raise ValueError("val_mask_map50_95 must exist iff status is completed/truncated")
        return self


class BudgetEntry(BaseModel):
    total_gpu_seconds: float
    granted_gpu_seconds: float
    charged_gpu_seconds: float
    remaining_before: float
    remaining_after: float
    overrun_seconds: float


class TrialRecord(BaseModel):
    """One line of trials.jsonl. No test-set field exists and extra keys are forbidden."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    campaign_id: str
    method: str
    repeat: int
    trial_index: int
    trial_id: str
    seed: int
    trainer_kind: str
    config: TrialConfig
    plan: Plan | None = None
    result: TrainResult
    budget: BudgetEntry
    reflection: str | None = None
    hypothesis_supported: Literal["yes", "no", "unclear"] | None = None
    llm: LLMUsage = Field(default_factory=LLMUsage)
    proposal_attempts: int = 1
    started_at: str
    ended_at: str
    wall_seconds: float  # incl. LLM latency; NOT charged to the GPU budget

    @property
    def scored(self) -> bool:
        return self.result.status in SCORED


class BudgetSnapshot(BaseModel):
    """Read-only budget view given to searchers."""

    total: float
    spent: float
    remaining: float
    min_trial: float
    n_trials: int
    n_rejected: int


class SearchResult(BaseModel):
    campaign_id: str
    method: str
    repeat: int
    sampler_seed: int
    selected_trial_id: str | None
    selected_config: TrialConfig | None
    selected_val_mask_map50_95: float | None
    selected_weights_path: str | None
    selected_weights_sha256: str | None
    n_trials: int
    n_scored: int
    n_failed: int
    n_rejected: int
    gpu_seconds_used: float
    overrun_seconds: float
    llm: LLMUsage
    wall_seconds: float
    stop_reason: Literal["budget_exhausted", "searcher_stop", "proposal_failures", "rejection_limit"]
