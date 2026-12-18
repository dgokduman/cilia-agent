"""Private, offline Ultralytics environment for every process that imports ultralytics.

``isolate_ultralytics()`` must run BEFORE the first ``import ultralytics`` of a process:

- ``YOLO_CONFIG_DIR`` is read once, when ``ultralytics.utils`` is first imported (``USER_CONFIG_DIR``), so the
  settings file is private (``<cache>/ultralytics/Ultralytics/settings.json``) and the user's global Ultralytics
  settings are never read or changed.
- ``YOLO_OFFLINE=1`` makes ``ONLINE`` False: no connectivity probe at import, no PyPI version check and no pip
  "AutoUpdate" inside a measured trial. A missing weights file is still downloaded.
- ``SETTINGS["sync"] = False`` gates the analytics ``Events`` object, which is created when
  ``ultralytics.utils.events`` is first imported, so updating SETTINGS right after the import suffices.
  Platform callbacks upload runs if ``ULTRALYTICS_API_KEY`` or the settings ``api_key`` is set; both are cleared.
- ``datasets_dir`` / ``weights_dir`` / ``runs_dir`` point outside the repository (the Ultralytics default is
  ``<git root>/runs`` etc., and the git root is found through ``.venv``).

Importing this module does not import ultralytics or torch.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

INTEGRATIONS = (
    "clearml",
    "comet",
    "dvc",
    "mlflow",
    "raytune",
    "tensorboard",
    "wandb",
    "vscode_msg",
    "openvino_msg",
)

_isolated: Path | None = None  # cache dir this process was isolated with (one per process)


def default_cache_dir() -> Path:
    """Outside the repo, so downloaded weights/datasets can never be committed. Override with CILIA_CACHE_DIR."""
    return (
        Path(os.environ.get("CILIA_CACHE_DIR") or Path.home() / ".cache" / "cilia-agent")
        .expanduser()
        .resolve()
    )


def ultralytics_settings(cache_dir: Path, weights_dir: Path) -> dict[str, Any]:
    """Settings written to the private Ultralytics settings file."""
    return {
        "sync": False,  # analytics events + crash reports off
        "api_key": "",  # platform upload callbacks stay inactive
        "datasets_dir": str(cache_dir / "datasets"),  # where coco8-seg etc. are auto-downloaded
        "weights_dir": str(weights_dir),
        "runs_dir": str(
            cache_dir / "runs"
        ),  # default would be <repo>/runs (GitRepo finds the repo via .venv)
        **dict.fromkeys(INTEGRATIONS, False),
    }


def ultralytics_config_dir(cache_dir: Path) -> Path:
    """Value of YOLO_CONFIG_DIR; Ultralytics keeps its settings.json in the ``Ultralytics`` sub-directory."""
    return cache_dir / "ultralytics"


def isolate_ultralytics(cache_dir: Path | None = None, *, weights_dir: Path | None = None) -> Path:
    """Isolate this process's Ultralytics (see module docstring) and return its private settings directory.

    ``cache_dir`` defaults to ``default_cache_dir()``, ``weights_dir`` to ``<cache_dir>/weights``. Idempotent: a
    repeated call is a no-op; without ``cache_dir`` it accepts the cache dir of the first call (so
    ``validate_weights`` inside the training worker keeps the worker's settings), and without ``weights_dir`` it
    keeps the weights dir already set. Raises ``RuntimeError`` if ultralytics was imported before the first call
    (it would be using the global settings file) or if another cache dir is requested later.
    """
    global _isolated
    cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    if _isolated is not None:
        if cache is not None and cache != _isolated:
            raise RuntimeError("Ultralytics is already isolated in this process with another cache directory")
        return _apply_settings(_isolated, Path(weights_dir) if weights_dir is not None else None)
    cache = cache or default_cache_dir()
    config_dir = ultralytics_config_dir(cache)
    if "ultralytics" in sys.modules or "ultralytics.utils" in sys.modules:
        user_dir = getattr(sys.modules.get("ultralytics.utils"), "USER_CONFIG_DIR", None)
        if user_dir is None or Path(user_dir).resolve().parent != config_dir.resolve():
            raise RuntimeError("isolate_ultralytics() must be called before ultralytics is imported")
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["YOLO_OFFLINE"] = "1"
    os.environ.pop("ULTRALYTICS_API_KEY", None)
    config_dir.mkdir(parents=True, exist_ok=True)
    settings_dir = _apply_settings(cache, Path(weights_dir) if weights_dir is not None else cache / "weights")
    _isolated = cache
    return settings_dir


def _apply_settings(cache: Path, weights_dir: Path | None) -> Path:
    """Write our settings (only if something differs) and verify that analytics are off."""
    from ultralytics.utils import SETTINGS

    wanted = ultralytics_settings(cache, weights_dir or cache / "weights")
    if weights_dir is None:
        wanted.pop("weights_dir")  # keep the weights dir an earlier call of this process chose
    if any(SETTINGS.get(k) != v for k, v in wanted.items()):
        SETTINGS.update(wanted)  # SettingsManager saves the private settings.json
    from ultralytics.utils.events import events

    if events.enabled:
        raise RuntimeError("Ultralytics analytics are still enabled")
    return Path(SETTINGS.file).parent
