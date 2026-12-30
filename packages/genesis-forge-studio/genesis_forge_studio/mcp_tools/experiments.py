"""Tools for the workspace's experiments: specs, their robots, and exporting them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from ..robots import RobotFiles
from .tool_group import DESTRUCTIVE, EDITS, READ_ONLY, ToolGroup, tool

# What describe_robot returns about each site
SITE_FIELDS = ("name", "link", "pos", "problem")


class ExperimentTools(ToolGroup):
    """Reading, editing and exporting the experiments in the open workspace."""

    @tool(READ_ONLY)
    def list_experiments(self) -> dict:
        """
        Every experiment in the studio's workspace: its id (which the other tools take), its
        kind ("spec" or "code"), its name and path, and its training defaults. Also the
        examples a new spec can start from, and the workspaces opened before, for
        open_workspace. "workspace" is None when none is open.
        """
        opened = self.studio.workspace_info()
        recent = {"recent_workspaces": opened["recent"]}
        if opened["workspace"] is None:
            return {"workspace": None, "experiments": [], "examples": [], **recent}
        return {**self.studio.experiments_info(), **recent}

    @tool(EDITS)
    async def open_workspace(self, path: str, create: bool = False) -> dict:
        """
        Switch the studio to another workspace folder, which it opens to from then on, and
        return it with the workspaces opened before. The person sees the switch in the
        studio too. Refused while a run is training, or while the person has unsaved edits.
        create makes the folder if it isn't there.
        """
        is_open = str(Path(path).expanduser().resolve()) == self.studio.workspace_path
        if not is_open and self.studio.lifetime.has_unsaved_edits():
            raise ToolError(
                "The person has unsaved edits in the studio. Ask them to save or undo them first."
            )
        await self.studio.open_workspace(Path(path), create)
        return self.studio.workspace_info()

    @tool(EDITS)
    def new_spec(self, name: str, start_from: str | None = None) -> dict:
        """
        Start a new spec in the workspace's specs/ folder. start_from is one of:
        - "blank" (the default): Genesis's Go2 robot on flat ground, with actuators for every
          joint and a position reset. Its observations, rewards and terminations are empty,
          and it has no actions yet.
        - an example's id, from list_experiments' "examples", which trains as it is.
        - a spec experiment's id, to copy it.
        """
        workspace = self.studio.workspace
        try:
            source = workspace.starting_point(start_from)
        except KeyError:
            raise ToolError(f"nothing to start from called '{start_from}'") from None
        try:
            return workspace.create_spec(name, source).to_dict()
        except (FileExistsError, PermissionError) as error:
            raise ToolError(str(error)) from None

    @tool(EDITS)
    def read_spec(self, experiment: str) -> dict:
        """
        A spec experiment's JSON, as saved, and the problems found in it. Pass its "revision"
        to save_spec.
        """
        saved = self.studio.read_spec(experiment)
        return {**saved, "errors": self.studio.spec_errors(saved["spec"], experiment)}

    @tool(DESTRUCTIVE)
    def save_spec(self, experiment: str, spec: dict[str, Any], revision: str) -> dict:
        """
        Replace a spec experiment's JSON with this one, the whole spec. A spec that can't be
        read isn't saved. One with other problems is, and they're returned in "errors",
        each with "where" it is, like "managers[2] (rewards).cfg.height.fn".

        revision is the one read_spec returned, or the last save_spec. If the person has
        changed the spec since, nothing is saved: read it again and make your change to that.
        """
        return self.studio.save_spec(experiment, spec, revision)

    @tool(DESTRUCTIVE)
    async def delete_experiment(self, experiment: str, with_runs: bool = False) -> dict:
        """
        Delete a spec experiment by moving its file to the computer's trash, where the person
        can get it back. with_runs moves its runs there too: their checkpoints, videos, logs and
        exports. Ask the person first, about the runs as well. Without with_runs they stay on
        disk, but the studio only lists runs of experiments it finds. Robot files and Python
        modules are always kept, since other experiments can use them. Refused while the
        experiment is training, or while the person has unsaved edits. Returns the "path" the
        file was at. A code experiment can't be deleted.
        """
        if self.studio.lifetime.has_unsaved_edits():
            raise ToolError(
                "The person has unsaved edits in the studio. Ask them to save or undo them first."
            )
        return await self.studio.delete_spec(experiment, with_runs)

    @tool(EDITS)
    async def check_build(self, experiment: str) -> dict:
        """
        Build the saved spec's environment once, with one env on the CPU, to find what only
        building it shows, like a link name the robot doesn't have. Takes a few seconds to a
        minute. Returns the observation and action sizes when it builds, or the error.
        """
        return await self.studio.check_build(experiment)

    @tool(READ_ONLY)
    async def describe_robot(self, experiment: str) -> dict:
        """
        The saved spec's robot, as Genesis builds it: its links, joints, and an MJCF
        robot's sites. A sensor goes on a link, with "link" and its offsets from it, or on
        a site, with {"site": "<name>"} in place of both. A site with a "problem" can't
        take one. The first call builds the robot, which takes a few seconds.

        "ground_height" is the z for scene.robot.pos that stands the robot on the ground in
        its default_pos (None if it has no collision shapes). After picking a new robot or
        changing default_pos, set it there, so it starts on the ground rather than in it or
        above it. A reset.position function without a position puts it back there.
        """
        spec = self.studio.read_spec(experiment)["spec"]
        folder = self.studio.spec_folder(experiment)
        _, preview = await self.studio.previewer.robot(spec["scene"]["robot"], folder)
        links = [
            {"name": link["name"], "parent": link["parent"]}
            for link in preview["links"]
        ]
        sites = [
            {field: site[field] for field in SITE_FIELDS} for site in preview["sites"]
        ]
        ground_height = await self.studio.previewer.ground_height(spec, folder)
        return {
            "links": links,
            "joints": preview["joints"],
            "sites": sites,
            "ground_height": ground_height,
        }

    @tool(READ_ONLY)
    def list_robots(self, experiment: str) -> dict:
        """
        Robot models the spec can use. "built_in" come with Genesis, and "workspace" are the
        robot files in the workspace. Each has the "file" and "morph" for scene.robot.
        "bundled" come with the studio, and add_bundled_robot copies one into the workspace.
        """
        files = RobotFiles(self.studio.workspace, self.studio.spec_folder(experiment))
        return files.choices()

    @tool(EDITS)
    def add_bundled_robot(self, experiment: str, robot: str) -> dict:
        """
        Copy a robot that comes with the studio into the workspace, by its id from
        list_robots. Returns the "file" and "morph" to put in scene.robot.
        """
        files = RobotFiles(self.studio.workspace, self.studio.spec_folder(experiment))
        try:
            return files.add_bundled(robot)
        except KeyError as error:
            raise ToolError(error.args[0]) from None
        except PermissionError as error:
            raise ToolError(str(error)) from None

    @tool(DESTRUCTIVE)
    def export_to_code(
        self, experiment: str, folder: str | None = None, overwrite: bool = False
    ) -> dict:
        """
        Write the saved spec out as a project of plain Python, like the Genesis Forge
        examples: environment.py (a ManagedEnvironment with its managers written out),
        train.py, eval.py and pyproject.toml. The code doesn't read the spec, so from then on
        the code is what changes.

        folder is relative to the workspace, unless it's absolute. Leave it out for one
        named after the spec, beside the spec's folder. A folder that already has a project
        isn't written over unless overwrite is true, so ask the person first. Returns the
        folder, the files written, and the experiment id of the new code experiment, which
        start_run takes, when the studio finds it.
        """
        return self.studio.export_spec(experiment, folder, overwrite)
