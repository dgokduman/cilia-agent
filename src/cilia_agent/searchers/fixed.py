"""Fixed reference configurations (configs/references.yaml): trained without any search.

The reference configs are deliberately NOT validated against the search space: they use 50 epochs and lr0
values outside the grid. They are run through core.runner.run_fixed and reported separately from the
search budget.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..core.types import REFERENCE_METHODS, TrialConfig

# keys a reference entry may have; anything else is most likely a typo (e.g. "overides") and must not be
# silently ignored, because a dropped override would change what the reference actually trains
_ALLOWED_KEYS = {"description", "config", "overrides", "seeds", "approximate_reconstruction"}


class Reference(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    config: TrialConfig
    overrides: dict[str, Any] = Field(default_factory=dict)  # extra YOLO.train kwargs, e.g. optimizer=auto
    seeds: list[int]
    notes: str = ""


def load_references(path: str | Path) -> dict[str, Reference]:
    """Read references.yaml into {name: Reference}, keeping the file order.

    The top-level ``seeds`` list applies to every reference unless an entry has its own ``seeds``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    default_seeds = list(raw.get("seeds", []))
    refs: dict[str, Reference] = {}
    for name, entry in raw.items():
        if name == "seeds":
            continue
        if name not in REFERENCE_METHODS:
            raise ValueError(f"unknown reference {name!r}; expected one of {list(REFERENCE_METHODS)}")
        unknown = set(entry) - _ALLOWED_KEYS
        if unknown:
            raise ValueError(f"reference {name!r} has unknown keys {sorted(unknown)}")
        notes = entry.get("description", "")
        if entry.get("approximate_reconstruction"):
            notes += " [approximate reconstruction]"
        refs[name] = Reference(
            name=name,
            config=TrialConfig(**entry["config"]),
            overrides=dict(entry.get("overrides") or {}),
            seeds=list(entry.get("seeds", default_seeds)),
            notes=notes,
        )
    return refs
