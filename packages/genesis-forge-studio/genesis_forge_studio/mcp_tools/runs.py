"""Tools for training: starting runs, and watching them."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import HTTPException
from pydantic import Field

from ..deploy import DeployContents
from ..metrics import group_tags, list_videos, training_tags
from ..runs import Device
from .tool_group import DESTRUCTIVE, EDITS, READ_ONLY, ToolGroup, tool


class RunTools(ToolGroup):
    """Starting, stopping and following training runs."""

    @tool(EDITS)
    async def start_run(
        self,
        experiment: str,
        num_envs: Annotated[int, Field(gt=0)] | None = None,
        max_iterations: Annotated[int, Field(gt=0)] | None = None,
        device: Device = "gpu",
    ) -> dict:
        """
        Train an experiment, as it's saved. Leave num_envs and max_iterations out for the
        experiment's own defaults. The studio runs one training at a time, so this one may
        be queued behind another. Returns the run, with the id the other run tools take.
        """
        found = self.studio.experiment(experiment)
        run = self.studio.start_run(
            found.id,
            num_envs or found.defaults["num_envs"],
            max_iterations or found.defaults["max_iterations"],
            device,
        )
        return run.to_dict()

    @tool(READ_ONLY)
    async def list_runs(self, experiment: str | None = None) -> list[dict]:
        """Training runs, newest first, of one experiment or of all of them."""
        return [run.to_dict() for run in self.studio.runs.list_runs(experiment)]

    @tool(READ_ONLY)
    async def get_run(self, run_id: str, log_lines: int = 40) -> dict:
        """
        A run's status ("queued", "running", "completed", "failed", "stopped", or
        "interrupted" when the studio stopped while it ran), the iteration it's on and about
        how long it has left, and the last lines it printed. Also the paths of its videos,
        newest first, and its checkpoints, the latest last. Training only logs the mean
        reward and episode length once episodes start ending, which a very short run may
        not reach.

        "iteration_sec" is how long the latest iteration took. "idle_sec" is how long a resumed
        run wasn't training between "started_at" and "ended_at", so leave it out of how long
        the run trained.
        """
        run = self.studio.run(run_id)
        log = self.studio.runs.log(run.id)
        # Ask for no lines first, to learn how many there are
        _, line_count = log.since(0, 0)
        lines, _ = log.since(max(0, line_count - log_lines), log_lines)
        log_dir = Path(run.log_dir)
        videos = [
            str(log_dir / "videos" / video["name"]) for video in list_videos(log_dir)
        ]
        checkpoints = run.trained_with()["checkpoints"]
        return {
            **run.to_dict(),
            "output": lines,
            "videos": videos,
            "checkpoints": checkpoints,
        }

    @tool(READ_ONLY)
    async def read_run_spec(self, run_id: str) -> dict:
        """
        What a run trained with: the run's own copy of its spec, its "seed", and the "git"
        commit, branch and changed files of each repository it used. Compare the spec with
        read_spec's to see what changed in the experiment since the run. A code experiment's run
        has no spec.
        """
        trained_with = self.studio.run(run_id).trained_with()
        return {key: trained_with[key] for key in ("spec", "seed", "git")}

    @tool(DESTRUCTIVE)
    async def stop_run(self, run_id: str) -> dict:
        """Stop a run, or take it out of the queue. Its checkpoints so far are kept."""
        run = self.studio.run(run_id)
        await self.studio.runs.stop(run.id)
        return run.to_dict()

    @tool(EDITS)
    async def resume_run(self, run_id: str) -> dict:
        """
        Go on with a run that was stopped, failed or was interrupted, from its latest checkpoint
        up to the number of iterations it was started with. It keeps the settings the experiment
        had when the run started, so to train settings changed since, start a new run. But the
        experiment's own Python modules and its robot's files are used as they are now. Only for
        experiments built in the studio.
        """
        return self.studio.resume_run(run_id).to_dict()

    @tool(EDITS)
    async def deploy_run(
        self,
        run_id: str,
        contents: DeployContents = "starter_kit",
        checkpoint: str | None = None,
    ) -> dict:
        """
        Export a spec's trained run for a robot, from its latest checkpoint unless you name
        another, like "model_100.pt". Takes up to a minute. A "bundle" is a .gfb file with
        the policy and how to use it, for a robot that already has a control program. A
        "starter_kit" is a .zip file with the bundle, a README, and a run.py where only
        reading the sensors and sending to the motors is left to write. Returns the file's
        path, where to download it from the address that serves these tools, and warnings to
        tell the person about, such as observations that most robots can't measure.

        run.py moves a real robot. Read the README in the .zip file before helping with it, and
        leave running it to the person. `python run.py --check` is safe, since it moves nothing.
        """
        if checkpoint is None:
            checkpoints = self.studio.run(run_id).trained_with()["checkpoints"]
            if not checkpoints:
                raise HTTPException(400, "The run hasn't saved a checkpoint yet")
            checkpoint = checkpoints[-1]["file"]
        made = await self.studio.deploy_run(run_id, checkpoint, contents)
        location = "/".join(map(quote, (run_id, "deploy", checkpoint, made["file"])))
        return {**made, "download": f"/api/runs/{location}"}

    @tool(READ_ONLY)
    def run_metrics(
        self, run_id: str, tags: list[str] | None = None, points: int = 20
    ) -> dict:
        """
        What a run has logged so far. For each tag: how many steps it has, its first, last,
        lowest and highest values, and about `points` evenly spaced [step, value] pairs.
        Leave tags out for the mean reward and episode length, plus every tag there is,
        grouped, like each reward and termination on its own under "Rewards" and
        "Terminations". A value of null was NaN or infinite, which means training diverged.
        """
        reader = self.studio.reader(self.studio.run(run_id))
        scalars = reader.scalars(tags or training_tags(reader.tags()))
        metrics = {tag: self._summary(pairs, points) for tag, pairs in scalars.items()}
        if tags:
            return {"metrics": metrics}
        return {"metrics": metrics, "tags": group_tags(reader.tags())}

    @staticmethod
    def _summary(pairs: list[list], points: int) -> dict:
        """
        One tag of a run's metrics, short enough for an assistant to read.

        Args:
            pairs: Every ``[step, value]`` the run has logged, in order.
            points: About how many of them to include.
        """
        if not pairs:
            return {"steps": 0}
        numbers = [value for _, value in pairs if value is not None]
        interval = max(1, len(pairs) // max(1, points))
        sampled = pairs[::interval]
        # Always end on the latest value
        if sampled[-1] != pairs[-1]:
            sampled.append(pairs[-1])
        return {
            "steps": len(pairs),
            "first": pairs[0],
            "last": pairs[-1],
            "min": min(numbers, default=None),
            "max": max(numbers, default=None),
            "points": sampled,
        }
