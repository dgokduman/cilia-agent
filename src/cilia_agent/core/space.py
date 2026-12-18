"""Discrete search space shared by every search method."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .types import TrialConfig

DIM_ORDER = ("model", "imgsz", "epochs", "lr0", "augmentation_profile")


@dataclass(frozen=True)
class SearchSpace:
    dimensions: dict[str, tuple[Any, ...]]

    @classmethod
    def from_yaml(cls, path: str | Path) -> SearchSpace:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        dims = raw["dimensions"]
        missing = set(DIM_ORDER) - set(dims)
        extra = set(dims) - set(DIM_ORDER)
        if missing or extra:
            raise ValueError(f"search space dims mismatch: missing={sorted(missing)} extra={sorted(extra)}")
        return cls({k: tuple(dims[k]) for k in DIM_ORDER})

    def version(self) -> str:
        canon = json.dumps({k: list(v) for k, v in self.dimensions.items()}, sort_keys=True)
        return hashlib.sha256(canon.encode()).hexdigest()[:12]

    @property
    def size(self) -> int:
        n = 1
        for v in self.dimensions.values():
            n *= len(v)
        return n

    def validate(self, raw: Mapping[str, Any]) -> tuple[TrialConfig | None, list[str]]:
        """Never raises. Error messages are written so an LLM can read and fix them."""
        errors: list[str] = []
        if not isinstance(raw, Mapping):
            return None, [f"config must be an object with keys {list(DIM_ORDER)}"]
        unknown = sorted(set(raw) - set(DIM_ORDER))
        if unknown:
            errors.append(f"unknown keys {unknown}; allowed keys are {list(DIM_ORDER)}")
        clean: dict[str, Any] = {}
        for dim in DIM_ORDER:
            allowed = self.dimensions[dim]
            if dim not in raw or raw[dim] is None:
                errors.append(f"missing '{dim}'; choose one of {list(allowed)}")
                continue
            value = raw[dim]
            match = self._match(value, allowed)
            if match is None:
                errors.append(f"{dim}={value!r} not allowed; choose one of {list(allowed)}")
            else:
                clean[dim] = match
        if errors:
            return None, errors
        return TrialConfig(**clean), []

    @staticmethod
    def _match(value: Any, allowed: tuple[Any, ...]) -> Any | None:
        for a in allowed:
            if isinstance(a, str):
                if isinstance(value, str) and value.strip().lower() == a.lower():
                    return a
            elif isinstance(a, int) and not isinstance(a, bool):
                try:
                    if float(value) == float(a) and float(value).is_integer():
                        return a
                except (TypeError, ValueError):
                    pass
            elif isinstance(a, float):
                try:
                    if np.isclose(float(value), a, rtol=1e-6, atol=0.0):
                        return a
                except (TypeError, ValueError):
                    pass
        return None

    def sample(self, rng: np.random.Generator) -> TrialConfig:
        return TrialConfig(**{k: v[int(rng.integers(len(v)))] for k, v in self.dimensions.items()})

    def all_configs(self) -> Iterator[TrialConfig]:
        for combo in itertools.product(*(self.dimensions[k] for k in DIM_ORDER)):
            yield TrialConfig(**dict(zip(DIM_ORDER, combo, strict=True)))

    def describe(self) -> str:
        """Deterministic text for the LLM system prompt."""
        lines = [f"- {k}: one of {list(v)}" for k, v in self.dimensions.items()]
        return "\n".join(lines)
