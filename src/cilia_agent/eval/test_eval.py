"""One-shot evaluation of the frozen selections on the held-out test set.

Guards (each refusal raises ``EvaluationRefused`` before any model is loaded):
1. the git tag ``selections-frozen`` exists and ``selections.json`` equals the version stored at that tag,
   so the test set can only ever score selections that were fixed without it;
2. the test set is used once: an existing ``test_results.jsonl`` that already holds every selection is final.
   ``force=True`` re-evaluates everything; the earlier file is never deleted but renamed to
   ``test_results.<UTC stamp>.jsonl``, and every new row records ``forced: true``. Without ``force`` only the
   MISSING rows of an interrupted evaluation are added (``resumed: true``), and only if the existing rows were
   made for the same frozen selections, the same test set and the same evaluation arguments;
3. every weights file still has the frozen sha256;
4. the fixed training args (batch, max_det, ...) are the ones the campaign ran with (campaign fingerprint).

The evaluation is ``trainers.validate.validate_weights`` - the very call that re-validated ``best.pt`` after
training and produced the selection score - with ``split="test"``, the selection's imgsz and ``batch`` /
``max_det`` from configs/fixed_train_args.yaml, so validation and test numbers come from identical code and
arguments. Every row records the hash of the test yaml and of the sorted test images and labels.
Nothing computed here flows back into a search: results go to results/<cid>/ only.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..core.store import append_jsonl, read_json
from ..data.fingerprint import DataFingerprintError, canonical_sha256, data_fingerprint, file_sha256
from ..trainers.ultralytics_trainer import load_fixed_args
from .freeze import (
    CAMPAIGN_FINGERPRINT_FILE,
    CONFIG_DIR,
    FROZEN_TAG,
    SELECTIONS_FILE,
    GitFn,
    load_selections,
    run_git,
    selections_sha256,
    sha256_file,
)

TEST_RESULTS_FILE = "test_results.jsonl"
TEST_YAML_ENV = "CILIA_TEST_YAML"
FIXED_ARGS_FILE = CONFIG_DIR / "fixed_train_args.yaml"
TEST_METRICS = (
    "test_mask_map50_95",
    "test_mask_map50",
    "test_mask_precision",
    "test_mask_recall",
    "test_box_map50_95",
)
# result key of validate_weights -> row key
METRIC_KEYS = {
    "mask_map50_95": "test_mask_map50_95",
    "mask_map50": "test_mask_map50",
    "mask_precision": "test_mask_precision",
    "mask_recall": "test_mask_recall",
    "box_map50_95": "test_box_map50_95",
}
# a resumed evaluation must use exactly these values of the earlier rows
SAME_FOR_ALL_ROWS = ("selections_sha256", "test_set_sha256", "device", "batch", "max_det")

# (weights, test_yaml, *, imgsz, device, batch, max_det) -> validate_weights-style dict (mask_map50_95, ...)
ValFn = Callable[..., Mapping[str, Any]]


class EvaluationRefused(RuntimeError):
    """A guard failed; the test set was not touched."""


def ultralytics_val(
    weights: Path, test_yaml: Path, *, imgsz: int, device: str, batch: int, max_det: int
) -> Mapping[str, Any]:
    """Default evaluator: THE validation call of the worker's re-validation, on the test split. Imported lazily
    so analysis machines need no ultralytics/torch."""
    from ..trainers.validate import validate_weights

    return validate_weights(
        weights, test_yaml, split="test", imgsz=imgsz, device=device, batch=batch, max_det=max_det
    )


def resolve_test_yaml(cli_value: str | Path | None) -> Path:
    value = cli_value or os.environ.get(TEST_YAML_ENV)
    if not value:
        raise EvaluationRefused(f"no test yaml: pass --test-yaml or set {TEST_YAML_ENV}")
    return Path(value)


def check_frozen(selections_path: Path, *, git_fn: GitFn = run_git) -> None:
    """Refuse unless the tag exists and stores exactly this selections.json.

    ``git show <tag>:./<file>`` resolves the path relative to ``cwd`` (git rev-parse docs), which avoids
    computing repo-relative paths by hand on Windows. JSON is compared parsed, because a Windows checkout
    may turn LF into CRLF without changing the content.
    """
    selections_path = Path(selections_path)
    if git_fn(["rev-parse", "-q", "--verify", f"refs/tags/{FROZEN_TAG}"], selections_path.parent) is None:
        raise EvaluationRefused(f"git tag {FROZEN_TAG!r} not found: freeze and tag the selections first")
    frozen = git_fn(["show", f"{FROZEN_TAG}:./{selections_path.name}"], selections_path.parent)
    if frozen is None:
        raise EvaluationRefused(f"{selections_path.name} is not part of tag {FROZEN_TAG!r}")
    current = json.loads(selections_path.read_text(encoding="utf-8"))
    if json.loads(frozen) != current:
        raise EvaluationRefused(
            f"{selections_path.name} differs from the version stored at tag {FROZEN_TAG!r}"
        )


def fingerprint_test_set(test_yaml: Path) -> dict[str, Any]:
    """Hashes of the test yaml's content and of the sorted test images + labels (names AND contents; see
    data.fingerprint), plus their combination ``test_set_sha256``. Digests and counts only."""
    test_yaml = Path(test_yaml)
    if not test_yaml.is_file():
        raise EvaluationRefused(f"test yaml not found (set via --test-yaml or {TEST_YAML_ENV})")
    data = yaml.safe_load(test_yaml.read_text(encoding="utf-8")) or {}
    if not data.get("test"):
        raise EvaluationRefused("test yaml has no 'test' split")
    try:
        files = data_fingerprint(test_yaml, ("test",))
    except DataFingerprintError as e:
        raise EvaluationRefused(f"test set: {e}") from e
    yaml_sha = file_sha256(test_yaml)
    return {
        "test_yaml_sha256": yaml_sha,
        "test_files_sha256": files["sha256"],
        "test_n_images": files["splits"]["test"]["images"],
        "test_n_labels": files["splits"]["test"]["labels"],
        "test_set_sha256": canonical_sha256({"yaml": yaml_sha, "files": files["sha256"]}),
    }


def evaluation_args(
    fixed_args_path: Path, campaign_dir: Path, frozen_fingerprint: str | None
) -> dict[str, int]:
    """batch and max_det of the fixed training args - refused unless the file is the one the campaign ran
    with (``fixed_train_args`` of its campaign fingerprint, which selections.json references)."""
    fp_path = Path(campaign_dir) / CAMPAIGN_FINGERPRINT_FILE
    if not fp_path.is_file():
        raise EvaluationRefused(f"campaign directory has no {CAMPAIGN_FINGERPRINT_FILE}")
    raw = read_json(fp_path)
    fingerprint = raw.get("fingerprint") or {}
    if frozen_fingerprint is not None and canonical_sha256(fingerprint) != frozen_fingerprint:
        raise EvaluationRefused(
            f"{CAMPAIGN_FINGERPRINT_FILE} differs from the one the selections were frozen with"
        )
    if not Path(fixed_args_path).is_file() or sha256_file(Path(fixed_args_path)) != fingerprint.get(
        "fixed_train_args"
    ):
        raise EvaluationRefused(
            "configs/fixed_train_args.yaml differs from the version the campaign ran with (batch/max_det "
            "of the test evaluation must equal those of the re-validation)"
        )
    try:
        fixed = load_fixed_args(fixed_args_path)
    except ValueError as e:
        raise EvaluationRefused(str(e)) from e
    return {"batch": int(fixed["batch"]), "max_det": int(fixed["max_det"])}


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of an existing test_results.jsonl; refused if a line is damaged (e.g. a crash mid-write)."""
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise EvaluationRefused(
                f"{TEST_RESULTS_FILE} line {i} is damaged; rerun with --force (the file is kept, renamed)"
            ) from e
    return rows


def _set_aside(out: Path) -> Path:
    """test_results.jsonl -> test_results.<UTC stamp>.jsonl (never deleted: every test use stays on record)."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")  # no ':' (not allowed in Windows names)
    aside = out.with_name(f"{out.stem}.{stamp}{out.suffix}")
    out.replace(aside)
    return aside


def evaluate_selections(
    selections_path: str | Path,
    test_yaml: str | Path,
    *,
    device: str,
    val_fn: ValFn | None = None,
    force: bool = False,
    campaign_dir: str | Path | None = None,
    git_fn: GitFn = run_git,
    fixed_args_path: str | Path = FIXED_ARGS_FILE,
) -> list[dict[str, Any]]:
    """Evaluate each frozen selection exactly once on the test split; write results/<cid>/test_results.jsonl.

    ``campaign_dir`` defaults to ``campaigns/<campaign_id>`` (relative to the working directory); weights
    paths in selections.json are relative to it. Returns all rows of the file, in selection order.
    """
    selections_path = Path(selections_path)
    if selections_path.name != SELECTIONS_FILE:
        raise EvaluationRefused(f"expected a {SELECTIONS_FILE} file")
    check_frozen(selections_path, git_fn=git_fn)
    test_yaml = Path(test_yaml)
    test_set = fingerprint_test_set(test_yaml)
    campaign_id, selections = load_selections(selections_path)
    root = Path(campaign_dir) if campaign_dir else Path("campaigns") / campaign_id
    frozen_fp = read_json(selections_path).get("campaign_fingerprint_sha256")
    eval_args = evaluation_args(Path(fixed_args_path), root, frozen_fp)
    frozen_sha = selections_sha256(selections_path)
    current = {
        "selections_sha256": frozen_sha,
        "test_set_sha256": test_set["test_set_sha256"],
        "device": device,
    }
    current |= eval_args

    out = selections_path.parent / TEST_RESULTS_FILE
    existing: list[dict[str, Any]] = []
    if out.exists() and not force:
        existing = _read_rows(out)
        for key in SAME_FOR_ALL_ROWS:
            if any(r.get(key) != current[key] for r in existing):
                raise EvaluationRefused(
                    f"{TEST_RESULTS_FILE} already exists with another {key}: the test set is evaluated once "
                    "(--force re-evaluates everything and keeps the old file, renamed)"
                )
    done = {(r.get("method"), r.get("repeat")) for r in existing}
    todo = [s for s in selections if (s.method, s.repeat) not in done]
    if existing and not todo:
        raise EvaluationRefused(
            f"{TEST_RESULTS_FILE} already holds every selection: the test set is evaluated once (force=True)"
        )

    # verify every hash BEFORE the first evaluation, so a mismatch never leaves a partial result file
    weights: dict[tuple[str, int], Path] = {}
    for s in todo:
        if s.weights_path is None:
            continue
        w = root / s.weights_path
        if not w.is_file() or sha256_file(w) != s.weights_sha256:
            raise EvaluationRefused(
                f"weights of {s.method}/r{s.repeat} missing or sha256 differs from frozen"
            )
        weights[(s.method, s.repeat)] = w

    val_fn = val_fn or ultralytics_val
    if out.exists() and force:
        _set_aside(out)  # rows below carry forced=true
    rows: list[dict[str, Any]] = []
    for s in todo:
        row: dict[str, Any] = {
            "campaign_id": campaign_id,
            "method": s.method,
            "repeat": s.repeat,
            "kind": s.kind,
            "trial_id": s.trial_id,
            "config": s.config.model_dump() if s.config else None,
            "val_mask_map50_95": s.val_mask_map50_95,
            "weights_sha256": s.weights_sha256,
            **current,
            **{k: v for k, v in test_set.items() if k != "test_set_sha256"},
            "imgsz": s.config.imgsz if s.config else None,
            "forced": force,
            "resumed": bool(existing),
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if s.config is None or (s.method, s.repeat) not in weights:
            row.update({"status": "no_selection", "n_images": None, **dict.fromkeys(TEST_METRICS)})
        else:
            m = val_fn(
                weights[(s.method, s.repeat)], test_yaml, imgsz=s.config.imgsz, **eval_args, device=device
            )
            metrics = {row_key: m.get(key) for key, row_key in METRIC_KEYS.items()}
            row.update(
                {
                    "status": "evaluated",
                    "n_images": m.get("n_images"),
                    **{k: None if v is None else float(v) for k, v in metrics.items()},
                }
            )
        append_jsonl(out, row)  # written as we go: what was evaluated is never lost
        rows.append(row)
    by_run = {(r["method"], r["repeat"]): r for r in [*existing, *rows]}
    return [by_run[(s.method, s.repeat)] for s in selections if (s.method, s.repeat) in by_run]
