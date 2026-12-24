"""Building a spec's environment once, to find the problems that only building it shows."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

# How many of the innermost calls to show of an error's traceback
TRACEBACK_FRAMES = 6


def check(spec_path: Path) -> dict:
    """Build the spec's environment with one env, reporting what it built or why it couldn't."""
    try:
        env = _build(spec_path)
        return {"ok": True, **_sizes(env)}
    except (Exception, SystemExit) as error:
        return {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "where": getattr(error, "where", ""),
            "output": traceback.format_exc(limit=-TRACEBACK_FRAMES),
        }


def _build(spec_path: Path) -> Any:
    # Imported here, so that check reports an error in importing them
    import genesis as gs
    import torch

    from genesis_forge.spec import SpecEnvironment, SpecError

    torch.set_default_device("cpu")
    gs.init(backend=gs.cpu, logging_level="warning")
    env = SpecEnvironment.from_file(spec_path, num_envs=1)
    env.build()
    if env.action_space is None:
        raise SpecError(
            "the environment has no action manager, so a policy can't move the robot. "
            "Add one, like PositionActionManager.",
            "managers",
        )
    env.reset()
    return env


def _sizes(env: Any) -> dict:
    """How many actions a built environment takes, and how many observations it returns."""
    observation_managers = env.managers["observation"]
    return {
        "actions": int(env.action_space.shape[-1]),
        "observations": {
            manager.name: int(manager.observation_space.shape[-1])
            for manager in observation_managers
        },
        # Each item's size, by manager id, for the builder's observation tables. A function's
        # output size can depend on the robot, so only a built environment has them.
        "observation_items": {
            manager_id: manager.item_sizes
            for manager_id, manager in env.managers_by_id.items()
            if manager in observation_managers
        },
    }
