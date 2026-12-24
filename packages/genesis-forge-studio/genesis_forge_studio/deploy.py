"""Making the files that run a trained policy on a robot."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Literal

from .code import module_times
from .one_off import run_module
from .robots import model_files
from .runs import Run, RunManager

logger = logging.getLogger(__name__)

# The bundle on its own, or in a zip file with a program that runs it
DeployContents = Literal["bundle", "starter_kit"]

#: The folder in a run's log directory that its exports go in, with one folder per checkpoint
EXPORT_FOLDER = "deploy"

# How many changed files to name in a warning, since a robot can have a mesh for every part
MAX_NAMED_FILES = 5


class DeployError(Exception):
    """A run that can't be exported. The message is for showing as is."""


class Deployer:
    """Exports trained runs, one at a time, since each builds an environment."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()

    async def export(
        self, run: Run, folder: Path, checkpoint: str, contents: DeployContents
    ) -> dict:
        """
        Export one of a run's checkpoints. Takes from a few seconds to a minute.

        Args:
            run: The run, of a spec.
            folder: The spec's folder, which its robot and modules are read from.
            checkpoint: The checkpoint's file name.
            contents: What to make.

        Returns:
            ``{"file": …, "path": …, "warnings": […]}``. The warnings are sentences about what
            to look out for on the robot.

        Raises:
            DeployError: If it can't be exported, or the exported policy doesn't match the
                trained one.
        """
        name = RunManager.slug(run.name)
        out_dir = self.export_dir(run, checkpoint)
        bundle_path = out_dir / f"{name}.gfb"
        kit_path = out_dir / f"{name}.zip"
        wants_kit = contents == "starter_kit"
        kit_args = ["--kit", str(kit_path)] if wants_kit else []
        async with self._lock:
            result = await run_module(
                "export_run", run.log_dir,
                "--checkpoint", checkpoint,
                "--out", str(bundle_path),
                *kit_args,
                cwd=folder,
            )  # fmt: skip
        if not result["ok"]:
            logger.warning(
                "Couldn't export run %s: %s", run.id, result.get("output", "")
            )
            raise DeployError(result["error"])
        path = kit_path if wants_kit else bundle_path
        warnings = [*result["warnings"], *self._changed_since(run, folder)]
        return {"file": path.name, "path": str(path), "warnings": warnings}

    @staticmethod
    def export_dir(run: Run, checkpoint: str) -> Path:
        """Where a checkpoint's exports go."""
        return Path(run.log_dir) / EXPORT_FOLDER / Path(checkpoint).stem

    @staticmethod
    def _changed_since(run: Run, folder: Path) -> list[str]:
        """
        A warning if the spec's robot or modules have changed since the run started.

        The run has its own copy of the spec, but not of the files the spec refers to. The export
        reads those as they are now, so it can describe a different robot than the policy knows.
        """
        started_at = run.started_at or run.created_at
        spec = json.loads((Path(run.log_dir) / "spec.json").read_text(encoding="utf-8"))
        robot_file = folder / spec["scene"]["robot"]["file"]
        # A robot that comes with Genesis isn't in the folder, and doesn't change
        files = model_files(robot_file) if robot_file.is_file() else []
        if spec.get("imports"):
            files += [Path(file) for file, _ in module_times(folder)]
        changed = [file.name for file in files if file.stat().st_mtime > started_at]
        if not changed:
            return []
        names = ", ".join(changed[:MAX_NAMED_FILES])
        others = len(changed) - MAX_NAMED_FILES
        if others > 0:
            names += f" and {others} more"
        return [
            f"These files have changed since the run started: {names}. The export uses them as "
            "they are now, so train again if the change affects the robot or its observations."
        ]
