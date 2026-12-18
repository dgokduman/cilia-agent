"""Command-line options shared by scripts/run_search.py, run_campaign.py, run_references.py and pilot_costs.py.

Every option defaults to configs/campaign.yaml; an override (other trainer, budget, device or search space)
automatically gets its own campaign id (see campaign.dev_campaign_id), so quick tests never land in the
directory of the real campaign.

``RunLog`` is the console of the run scripts: every line is printed with flush=True (so a redirected or
piped overnight log is always current) and appended to ``campaigns/<cid>/logs/<script>_<UTC stamp>.log``,
which is git-ignored with the rest of campaigns/. Log files never go to the repository root.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .agent.scripted import scripted_client
from .campaign import (
    CAMPAIGNS_DIR,
    CONFIG_DIR,
    SPACE_FILE,
    CampaignConfig,
    build_trainer,
    data_fingerprint,
    dev_campaign_id,
    load_config,
    with_overrides,
)
from .core.protocols import Trainer
from .core.space import SearchSpace


def add_common_args(ap: argparse.ArgumentParser, *, search: bool = True, runs: bool = True) -> None:
    """``search``: options that only matter for searches; ``runs``: options for scripts that write runs."""
    g = ap.add_argument_group("campaign settings (default: configs/campaign.yaml)")
    g.add_argument("--config", type=Path, default=CONFIG_DIR / "campaign.yaml", help="campaign yaml")
    g.add_argument("--trainer", choices=["mock", "ultralytics"], help="mock = synthetic and instant")
    g.add_argument("--device", help='"0" = first CUDA GPU, "mps" = Apple Silicon, "cpu"')
    g.add_argument("--data", help="training data yaml (default: the file named by $CILIA_DATA_YAML)")
    g.add_argument("--campaigns-dir", type=Path, default=CAMPAIGNS_DIR, help="where run directories go")
    if runs:
        g.add_argument(
            "--campaign-id", help="default: campaign_id, plus a settings hash if you override anything"
        )
        g.add_argument(
            "--restart-run", action="store_true", help="move a half-finished run aside and run it again"
        )
    if search:
        g.add_argument("--budget", type=float, help="GPU seconds per search (quick tests only)")
        g.add_argument("--min-trial", type=float, help="end a search when less than this remains")
        g.add_argument("--space", type=Path, default=SPACE_FILE, help="search space yaml (tests only)")
        g.add_argument("--fake-llm", action="store_true", help="scripted stand-in instead of Ollama")


@dataclass
class Setup:
    cfg: CampaignConfig
    space: SearchSpace
    trainer: Trainer
    campaign_id: str
    client: Any  # None = build the Ollama client from the config when an LLM method needs it


def setup(args: argparse.Namespace) -> Setup:
    base = load_config(args.config)
    cfg = with_overrides(
        base,
        trainer=args.trainer,
        device=args.device,
        budget=getattr(args, "budget", None),
        min_trial=getattr(args, "min_trial", None),
    )
    space = SearchSpace.from_yaml(getattr(args, "space", None) or SPACE_FILE)
    trainer = build_trainer(cfg, data_yaml=args.data)
    scripted = bool(getattr(args, "fake_llm", False))
    client = scripted_client(space) if scripted else None
    deviations: dict[str, Any] = {}
    if scripted:
        deviations["llm"] = "scripted"
    if args.data and args.data != os.environ.get(cfg.data_yaml_env):
        deviations["data"] = data_fingerprint(trainer)
    campaign_id = args.campaign_id or dev_campaign_id(cfg, base, space, deviations=deviations)
    return Setup(cfg, space, trainer, campaign_id, client)


class RunLog:
    """print(..., flush=True) plus a copy in campaigns/<cid>/logs/<script>_<UTC stamp>.log.

    Only what the scripts print goes there (numbers, enums, campaign/method/repeat ids, error messages that
    name no data file). Call with ``err=True`` for stderr."""

    def __init__(self, campaigns_dir: Path, campaign_id: str, script: str):
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")  # no ':' (not allowed in Windows names)
        self.path = Path(campaigns_dir) / campaign_id / "logs" / f"{script}_{stamp}.log"

    def __call__(self, msg: str = "", *, err: bool = False) -> None:
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")


def echo(msg: str = "", *, err: bool = False) -> None:
    """Flushed print for messages before a campaign id (and thus a RunLog) exists."""
    print(msg, file=sys.stderr if err else sys.stdout, flush=True)
