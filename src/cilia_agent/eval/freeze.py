"""Freeze the selected model of every run BEFORE the test set is touched.

Why: the held-out test set may be evaluated exactly once, and only for selections that were fixed using
validation data alone. Freezing writes ``results/<cid>/selections.json`` (hashes, no weights, no absolute
paths); the students then commit it and create the annotated git tag ``selections-frozen``. The test
evaluation (``eval.test_eval``) refuses to run unless the file still equals the tagged version.

Completeness: a campaign can only be frozen when every PLANNED run exists (methods x repeats of
configs/campaign.yaml, references x seeds of configs/references.yaml), its manifest says ``complete``, every
run was made under the campaign's fingerprint (``campaign_fingerprint.json``, written by its first run) and,
for the real campaign, with the Ultralytics trainer. ``allow_missing`` (``--allow-missing``) relaxes only the
"every planned run exists" rule, and only for development campaigns.

All git calls go through ``run_git`` (read-only commands only) so tests can replace it with a stub.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from ..core.store import read_json, write_json
from ..core.types import REFERENCE_METHODS, SCHEMA_VERSION, SearchResult, TrialConfig
from ..data.fingerprint import canonical_sha256
from ..searchers.fixed import load_references

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
CAMPAIGN_FINGERPRINT_FILE = "campaign_fingerprint.json"  # written by campaign.check_campaign

FROZEN_TAG = "selections-frozen"
SELECTIONS_FILE = "selections.json"
SELECTION_RULE = (
    "argmax validation mask mAP50-95 of re-validated best.pt over scored trials; "
    "ties: higher val mask mAP50, then fewer GPU seconds, then earlier trial"
)

# (args, cwd) -> stdout, or None when git fails (not a repo, unknown ref, git not installed)
GitFn = Callable[[Sequence[str], Path | None], str | None]


class FreezeError(RuntimeError):
    """Selections cannot be frozen (missing weights, hash mismatch, inconsistent layout, dirty tree)."""


@dataclass(frozen=True)
class CampaignPlan:
    """The runs a campaign must contain before it can be frozen. ``main_campaign_id`` is campaign.yaml's id:
    every other campaign id is a development campaign."""

    main_campaign_id: str
    runs: tuple[tuple[str, int], ...]  # (method, repeat); for references repeat = seed index


def load_plan(config_dir: Path = CONFIG_DIR) -> CampaignPlan:
    """methods x repeats of campaign.yaml, then every reference x its seeds of references.yaml."""
    camp = yaml.safe_load((Path(config_dir) / "campaign.yaml").read_text(encoding="utf-8")) or {}
    refs = load_references(Path(config_dir) / "references.yaml")
    runs = [(str(m), r) for m in camp.get("methods", []) for r in range(int(camp.get("repeats", 0)))]
    runs += [(name, k) for name, ref in refs.items() for k in range(len(ref.seeds))]
    return CampaignPlan(str(camp.get("campaign_id", "")), tuple(runs))


class Selection(BaseModel):
    method: str
    repeat: int
    kind: Literal["search", "reference"]
    trial_id: str | None  # None if the run produced no scored trial
    config: TrialConfig | None
    val_mask_map50_95: float | None
    weights_sha256: str | None
    weights_path: str | None  # POSIX path RELATIVE to the campaign dir (portable between Windows and macOS)


def run_git(args: Sequence[str], cwd: Path | None = None) -> str | None:
    """Run a read-only git command. Returns stdout, or None if git is missing or the command fails."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_search_results(campaign_dir: Path) -> list[Path]:
    """campaigns/<cid>/<method>/r<k>/search_result.json, for searches and references alike."""
    return sorted(campaign_dir.glob("*/r*/search_result.json"))


def resolve_weights(raw: str, run_dir: Path, trial_id: str) -> Path | None:
    """Find the weights file the trainer recorded.

    The trainer may have stored an absolute path from another machine (the main runs happen on a
    Windows PC, analysis may happen on macOS), so the last fallback rebuilds the path from the uniform
    layout ``<run_dir>/trials/<trial_id>/...``.
    """
    candidates = (
        [Path(raw)] if Path(raw).is_absolute() else [run_dir / raw, run_dir.parent.parent / raw, Path(raw)]
    )
    parts = (PureWindowsPath(raw) if "\\" in raw else PurePosixPath(raw)).parts
    if trial_id in parts:
        candidates.append(run_dir.joinpath("trials", *parts[parts.index(trial_id) :]))
    return next((p for p in candidates if p.is_file()), None)


def _selection_for_run(sr_path: Path, campaign_dir: Path, errors: list[str]) -> Selection | None:
    run_dir = sr_path.parent
    where = run_dir.relative_to(campaign_dir).as_posix()
    sr = SearchResult.model_validate(read_json(sr_path))
    if sr.campaign_id != campaign_dir.name:
        errors.append(f"{where}: campaign_id {sr.campaign_id!r} != directory name {campaign_dir.name!r}")
    if (sr.method, f"r{sr.repeat}") != (run_dir.parent.name, run_dir.name):
        errors.append(f"{where}: search_result says {sr.method}/r{sr.repeat}")
    kind = "reference" if sr.method in REFERENCE_METHODS else "search"
    if sr.selected_trial_id is None:  # all trials failed: kept so tables show the failure honestly
        return Selection(
            method=sr.method,
            repeat=sr.repeat,
            kind=kind,
            trial_id=None,
            config=None,
            val_mask_map50_95=None,
            weights_sha256=None,
            weights_path=None,
        )
    if not sr.selected_weights_path or not sr.selected_weights_sha256:
        errors.append(f"{where}: selected trial {sr.selected_trial_id} has no weights path or sha256")
        return None
    weights = resolve_weights(sr.selected_weights_path, run_dir, sr.selected_trial_id)
    if weights is None:
        errors.append(f"{where}: weights file of {sr.selected_trial_id} not found")
        return None
    digest = sha256_file(weights)
    if digest != sr.selected_weights_sha256:
        errors.append(
            f"{where}: sha256 mismatch for {sr.selected_trial_id} (file {digest[:12]}, "
            f"recorded {sr.selected_weights_sha256[:12]})"
        )
        return None
    try:
        rel = weights.resolve().relative_to(campaign_dir.resolve()).as_posix()
    except ValueError:
        errors.append(f"{where}: weights of {sr.selected_trial_id} lie outside the campaign directory")
        return None
    return Selection(
        method=sr.method,
        repeat=sr.repeat,
        kind=kind,
        trial_id=sr.selected_trial_id,
        config=sr.selected_config,
        val_mask_map50_95=sr.selected_val_mask_map50_95,
        weights_sha256=digest,
        weights_path=rel,
    )


def campaign_fingerprint_sha256(campaign_dir: Path) -> str:
    """sha256 of the campaign fingerprint every run's manifest must record (FreezeError if missing/edited)."""
    path = Path(campaign_dir) / CAMPAIGN_FINGERPRINT_FILE
    if not path.is_file():
        raise FreezeError(
            f"{Path(campaign_dir).name}: no {CAMPAIGN_FINGERPRINT_FILE} (runs made by older code?)"
        )
    raw = read_json(path)
    sha = canonical_sha256(raw.get("fingerprint"))
    if raw.get("fingerprint_sha256") != sha:
        raise FreezeError(f"{CAMPAIGN_FINGERPRINT_FILE} was edited (its sha256 does not match its content)")
    return sha


def _run_key(sr_path: Path) -> tuple[str, int] | None:
    method, rk = sr_path.parent.parent.name, sr_path.parent.name
    return (method, int(rk[1:])) if rk[1:].isdigit() else None


def missing_runs(campaign_dir: Path, plan: CampaignPlan) -> list[str]:
    """Planned runs without a search_result.json, as 'method/rK' (no paths)."""
    found = {_run_key(p) for p in find_search_results(Path(campaign_dir))}
    return [f"{m}/r{r}" for m, r in plan.runs if (m, r) not in found]


def _check_manifest(run_dir: Path, where: str, fp_sha: str, *, dev: bool, errors: list[str]) -> None:
    path = run_dir / "manifest.json"
    if not path.is_file():
        errors.append(f"{where}: no manifest.json")
        return
    m = read_json(path)
    if m.get("status") != "complete":
        errors.append(f"{where}: manifest status {m.get('status')!r}, not 'complete'")
    if m.get("campaign_fingerprint_sha256") != fp_sha:
        errors.append(f"{where}: made under another campaign fingerprint (other settings or code)")
    if not dev and m.get("trainer_kind") != "ultralytics":
        errors.append(f"{where}: trainer {m.get('trainer_kind')!r}; the real campaign needs 'ultralytics'")


def collect_selections(
    campaign_dir: Path, *, plan: CampaignPlan | None = None, allow_missing: bool = False
) -> list[Selection]:
    """Check completeness (see module docstring), read every run's selection and verify its weights.
    Raises FreezeError listing ALL problems. ``plan`` defaults to configs/campaign.yaml + references.yaml."""
    campaign_dir = Path(campaign_dir)
    plan = plan or load_plan()
    dev = campaign_dir.name != plan.main_campaign_id
    if allow_missing and not dev:
        raise FreezeError(
            f"--allow-missing is only for development campaigns; {campaign_dir.name} must be complete"
        )
    paths = find_search_results(campaign_dir)
    if not paths:
        raise FreezeError(f"no */r*/search_result.json under {campaign_dir.name}")
    fp_sha = campaign_fingerprint_sha256(campaign_dir)
    errors: list[str] = []
    missing = missing_runs(campaign_dir, plan)
    if missing and not allow_missing:
        errors.append(
            f"{len(missing)} planned run(s) missing or unfinished: {', '.join(missing)} "
            "(finish them; --allow-missing exists for development campaigns only)"
        )
    unplanned = [p.parent.relative_to(campaign_dir).as_posix() for p in paths if _run_key(p) not in plan.runs]
    if unplanned and not dev:
        errors.append(f"runs not planned in campaign.yaml / references.yaml: {', '.join(unplanned)}")
    selections = []
    for p in paths:
        _check_manifest(
            p.parent, p.parent.relative_to(campaign_dir).as_posix(), fp_sha, dev=dev, errors=errors
        )
        if (s := _selection_for_run(p, campaign_dir, errors)) is not None:
            selections.append(s)
    if errors:
        raise FreezeError("cannot freeze selections:\n  " + "\n  ".join(errors))
    return selections


def selections_payload(
    campaign_id: str,
    selections: Sequence[Selection],
    *,
    campaign_fingerprint_sha256: str | None = None,
    missing: Sequence[str] = (),
) -> dict[str, Any]:
    """Deterministic content (no timestamps), so re-running the freeze reproduces the tagged file."""
    return {
        "schema_version": SCHEMA_VERSION,
        "campaign_id": campaign_id,
        "campaign_fingerprint_sha256": campaign_fingerprint_sha256,
        "selection_rule": SELECTION_RULE,
        "missing_runs": list(missing),  # empty unless a development campaign was frozen with allow_missing
        "selections": [s.model_dump(mode="json") for s in selections],
    }


def freeze_selections(
    campaign_dir: Path,
    results_dir: Path = Path("results"),
    *,
    plan: CampaignPlan | None = None,
    allow_missing: bool = False,
) -> Path:
    """Write results/<cid>/selections.json and return its path."""
    campaign_dir = Path(campaign_dir)
    plan = plan or load_plan()
    selections = collect_selections(campaign_dir, plan=plan, allow_missing=allow_missing)
    out = Path(results_dir) / campaign_dir.name / SELECTIONS_FILE
    payload = selections_payload(
        campaign_dir.name,
        selections,
        campaign_fingerprint_sha256=campaign_fingerprint_sha256(campaign_dir),
        missing=missing_runs(campaign_dir, plan),
    )
    write_json(out, payload)
    return out


def load_selections(path: Path) -> tuple[str, list[Selection]]:
    raw = read_json(Path(path))
    return raw["campaign_id"], [Selection.model_validate(s) for s in raw["selections"]]


def tag_exists(tag: str = FROZEN_TAG, *, git_fn: GitFn = run_git, cwd: Path | None = None) -> bool:
    return git_fn(["rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd) is not None


def dirty_files(
    *, ignore: Sequence[Path] = (), git_fn: GitFn = run_git, cwd: Path | None = None
) -> list[str]:
    """Uncommitted changes (incl. untracked files), except the paths in ``ignore``. Raises if not a repo."""
    top = git_fn(["rev-parse", "--show-toplevel"], cwd)
    status = git_fn(["status", "--porcelain", "--untracked-files=all"], cwd)
    if top is None or status is None:
        raise FreezeError("not inside a git repository (or git is not installed)")
    root = Path(top.strip()).resolve()
    skip = set()
    for p in ignore:
        try:
            skip.add(Path(p).resolve().relative_to(root).as_posix())
        except ValueError:
            pass
    lines = [ln for ln in status.splitlines() if ln.strip()]
    return [ln for ln in lines if ln[3:].strip().strip('"') not in skip]


def selections_sha256(path: Path) -> str:
    """sha256 of the canonical JSON, so LF (macOS) and CRLF (Windows checkout) copies hash the same."""
    return canonical_sha256(read_json(Path(path)))


def tag_commands(selections_path: Path, campaign_id: str, sha: str) -> list[str]:
    """The exact commands the students run themselves (this code never commits or tags)."""
    rel = Path(selections_path).as_posix()
    return [
        f"git add {rel}",
        f'git commit -m "Freeze selections for {campaign_id}"',
        f'git tag -a {FROZEN_TAG} -m "Selections frozen for {campaign_id} (selections.json sha256 {sha})"',
    ]


def freeze_for_tag(
    campaign_dir: Path,
    results_dir: Path = Path("results"),
    *,
    git_fn: GitFn = run_git,
    plan: CampaignPlan | None = None,
    allow_missing: bool = False,
) -> tuple[Path, list[str]]:
    """``--tag`` mode: refuse if already tagged or if the tree has other uncommitted changes, then
    freeze and return the git commands to print. A clean tree means the tag points at the exact code
    that produced the selections."""
    campaign_dir = Path(campaign_dir)
    out = Path(results_dir) / campaign_dir.name / SELECTIONS_FILE
    if tag_exists(git_fn=git_fn):
        raise FreezeError(f"tag {FROZEN_TAG!r} already exists: selections are frozen and must not change")
    dirty = dirty_files(ignore=[out], git_fn=git_fn)
    if dirty:
        raise FreezeError("git tree is not clean; commit or stash first:\n  " + "\n  ".join(dirty))
    out = freeze_selections(campaign_dir, results_dir, plan=plan, allow_missing=allow_missing)
    return out, tag_commands(out, campaign_dir.name, selections_sha256(out))
