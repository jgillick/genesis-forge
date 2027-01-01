"""Checking a checkpoint before anything loads it."""

from __future__ import annotations

from pathlib import Path


def require_safe_checkpoint(path: Path) -> None:
    """
    Refuse a checkpoint that has more in it than numbers and settings.

    A checkpoint can hold code that runs when it's loaded, and rsl_rl loads it without checking.
    Someone could have sent this one along with their workspace.

    Raises:
        ValueError: It has something else in it, or it can't be read.
    """
    # torch is slow to import
    import torch

    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            f"{path.name} is damaged, or has something in it besides a trained policy, so the "
            "studio won't load it. A checkpoint like that could run code on your computer."
        ) from error
