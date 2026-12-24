"""Getting ready to log a run to Weights & Biases, when its spec asks for that."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def logs_to_wandb(runner_cfg: dict[str, Any]) -> bool:
    """Whether an rsl_rl runner config logs to wandb, in either form rsl_rl takes."""
    logger = runner_cfg.get("logger")
    if isinstance(logger, dict):
        logger = logger.get("class_name")
    return logger in ("wandb", "WandbLogWriter")


def prepare_wandb(log_dir: Path) -> None:
    """
    Check that wandb can log, and choose where it keeps its files.

    rsl_rl only starts wandb once the environment is built, which can take minutes, so this
    finds a problem before then.

    Raises:
        SystemExit: wandb isn't installed, or nobody is logged in to it.
    """
    # rsl_rl uploads every video it finds in the run's folder. wandb's own copies can't be in
    # there, or each one would be uploaded again.
    os.environ.setdefault("WANDB_DIR", str(log_dir.parent))

    try:
        import wandb
    except ModuleNotFoundError:
        raise SystemExit(
            "This spec logs to Weights & Biases, but wandb isn't installed. Install it with "
            "`pip install 'genesis-forge-studio[wandb]'`, or clear the wandb project in the "
            "Training settings."
        ) from None

    is_online = wandb.setup().settings.mode in ("online", "shared")
    if not is_online:
        return
    try:
        # This fails without an API key
        wandb.Api()
    except wandb.errors.UsageError:
        raise SystemExit(
            "This spec logs to Weights & Biases, but you aren't logged in. Run `wandb login` "
            "in a terminal, then train again."
        ) from None
