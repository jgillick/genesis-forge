"""
The studio's tools for AI assistants, as an MCP server at ``/mcp``.

An assistant like Claude Code connects to the running studio and works on the same
experiments you see in the browser: it reads and edits specs, searches the catalog of
functions, writes your own, checks the build, and starts and watches training runs. Every
tool calls the same code as the studio's own routes, so nothing here works differently.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from genesis_forge.spec import Registry
from genesis_forge.spec.registry import ManagerInfo
from genesis_forge.spec.schema import TrainingSpec

from .code import CodeError, function_module
from .metrics import TRAINING_TAGS, group_tags, list_videos
from .preview import PreviewError
from .robots import RobotFiles
from .runs import Device
from .studio import Studio

INSTRUCTIONS = """
Genesis Forge Studio builds and trains reinforcement learning environments for robots,
with the Genesis Forge framework. An experiment is either a spec (a JSON file that
describes the whole environment, which these tools can edit) or a code project (a folder
with environment.py and train.py, which they can only train).

A spec has a `scene` (the robot, terrain, sensors, objects and camera), a list of
`managers`, and the `training` settings. Each manager is {"id", "class", "args"}. In args:
- {"$ref": "<manager id>"}, {"$ref": "robot"}, {"$ref": "sensors.<name>"} or
  {"$ref": "objects.<name>"} points at another part of the environment.
- scene.objects are groups of primitive shapes, like obstacles: {"shape": "Box" |
  "Sphere" | "Cylinder", the shape's sizes ("size" [x, y, z], "radius", "height"),
  "count", "pos", "fixed", "colors"}. A group is a list where a list of entities is
  taken, and the object itself for a group of one. Give an event a group as its
  "entity", like a reset that scatters them, and it runs once for each object.
- {"$fn": "<function>", "args": {...}} is an MDP function: a reward, termination,
  observation or event. The EventManager runs events on_startup, on_reset (where the
  robot is placed for each episode) and on_interval. A function acts on the robot
  unless its "entity" says otherwise. Built-in ones are named like "rewards.base_height"; your
  own like "my_rewards.stay_upright", for a module next to the spec, which the spec
  lists in its "imports".
- {"$obj": "<value>", "args": {...}} is a value class, like NoisyValue or MotorSpec.
- {"$tensor": [...]} is a tensor, with "per_env": true for one row in each environment.
- {"$code": "my_package.module:name"} is anything else Python can import.

The scene, besides objects:
- scene.sensors is {"<name>": {"type": "<sensor>", ...its options}}, on a "link" with
  offsets, or on a "site". A sensor that casts rays takes a "pattern", {"type":
  "<pattern>", ...its options}.
- scene.terrain is {"type": "plane"}, or {"type": "layout", "grid": [[...], ...], "args":
  {...TerrainLayout's options}}, where each cell of the grid is a subterrain, {"type":
  "<subterrain>", ...its options}.
- scene.sim and scene.rigid are Genesis's simulation settings, the "option" entries.
search_catalog lists the sensors, patterns, subterrains, values and options there are, and
describe gives their settings.

To change an environment: read_spec, find what to add with search_catalog and describe,
then save_spec with the whole edited spec, which returns any problems it finds. Some
problems only show when Genesis builds the environment, so check_build afterwards. When
no built-in function fits, write_code a module next to the spec, try_function it, and
add it to the spec. Then start_run, and follow it with get_run and run_metrics.

When the person would rather go on in code, export_to_code writes the spec out as a plain
Python project, which is then a code experiment of its own.

A workspace with Python code runs none of it until the person trusts the workspace. Tools
that need it say so. You can't grant that: ask the person to look at where the workspace
came from, and to click Trust in the studio.

The person may have the same spec open in the studio. It reloads a spec that changed on
disk when it has no unsaved edits of its own, and asks them first when it does.
"""

# What each tool is marked as, so an assistant can ask the person before running some of them
#: The tool changes nothing
READ_ONLY = ToolAnnotations(readOnlyHint=True)
#: The tool adds something, or runs the workspace's own code, which can do anything
EDITS = ToolAnnotations(readOnlyHint=False, destructiveHint=False)
#: The tool replaces what's in a file, or ends a run
DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True)

# How the studio reports what went wrong
STUDIO_ERRORS = (HTTPException, CodeError, PreviewError)

# What describe_robot returns about each site
SITE_FIELDS = ("name", "link", "pos", "problem")


def _tables(catalog: Registry) -> dict[str, dict[str, ManagerInfo]]:
    """What a catalog lists besides functions, which have categories of their own."""
    return {
        "manager": catalog.managers,
        "sensor": catalog.sensors,
        "pattern": catalog.patterns,
        "subterrain": catalog.subterrains,
        "value": catalog.values,
        "morph": catalog.morphs,
        "option": catalog.options,
    }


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


def create_mcp_server(studio: Studio) -> MCPServer:
    """The MCP server for a studio, with its tools bound to it."""
    mcp = MCPServer(
        "genesis-forge-studio",
        title="Genesis Forge Studio",
        instructions=INSTRUCTIONS.strip(),
    )

    def tool(annotations: ToolAnnotations) -> Callable[[Callable], Callable]:
        """
        Register a function as a tool. MCP hides an ordinary exception behind a generic message,
        so the studio's own errors are raised again as ToolErrors, which the assistant can read.
        """

        def tool_error(error: Exception) -> ToolError:
            message = error.detail if isinstance(error, HTTPException) else error
            return ToolError(str(message))

        def register(function: Callable) -> Callable:
            is_async = inspect.iscoroutinefunction(function)
            if is_async:

                @functools.wraps(function)
                async def wrapper(*args: Any, **kwargs: Any) -> Any:
                    try:
                        return await function(*args, **kwargs)
                    except STUDIO_ERRORS as error:
                        raise tool_error(error) from error

            else:

                @functools.wraps(function)
                def wrapper(*args: Any, **kwargs: Any) -> Any:
                    try:
                        return function(*args, **kwargs)
                    except STUDIO_ERRORS as error:
                        raise tool_error(error) from error

            return mcp.tool(annotations=annotations)(wrapper)

        return register

    def catalog_for(experiment_id: str | None) -> Registry:
        """The catalog a spec can use: the built-in one, plus its imports and its own modules."""
        if experiment_id is None:
            return studio.registry([])
        imports = studio.read_spec(experiment_id)["spec"].get("imports", [])
        modules = studio.code_files(experiment_id).modules()
        try:
            return studio.registry([*imports, *modules], experiment_id)
        except HTTPException:
            # The workspace isn't trusted
            raise
        except Exception as error:
            # The modules can raise anything when they're imported
            raise ToolError(f"{type(error).__name__}: {error}") from error

    """
    Experiments and specs
    """

    @tool(READ_ONLY)
    def list_experiments() -> dict:
        """
        Every experiment in the studio's workspace: its id (which the other tools take), its
        kind ("spec" or "code"), its name and path, and its training defaults. Also the
        examples a new spec can start from.
        """
        return studio.experiments_info()

    @tool(EDITS)
    async def open_workspace(path: str, create: bool = False) -> dict:
        """
        Switch the studio to another workspace folder, which it opens to from then on, and
        return it with the workspaces opened before. The person sees the switch in the
        browser too. Refused while a run is training. create makes the folder if it isn't
        there.
        """
        await studio.open_workspace(Path(path), create)
        return studio.workspace_info()

    @tool(EDITS)
    def new_spec(name: str, start_from: str | None = None) -> dict:
        """
        Start a new spec in the workspace's specs/ folder. start_from is one of:
        - "blank" (the default): Genesis's Go2 robot on a plane, with actuators for every
          joint and a position reset. Its observations, rewards and terminations are empty,
          and it has no actions yet.
        - an example's id, from list_experiments' "examples", which trains as it is.
        - a spec experiment's id, to copy it.
        """
        workspace = studio.workspace
        try:
            source = workspace.starting_point(start_from)
        except KeyError:
            raise ToolError(f"nothing to start from called '{start_from}'") from None
        try:
            return workspace.create_spec(name, source).to_dict()
        except FileExistsError as error:
            raise ToolError(str(error)) from None

    @tool(EDITS)
    def read_spec(experiment: str) -> dict:
        """
        A spec experiment's JSON, as saved, and the problems found in it. Pass its "revision"
        to save_spec.
        """
        saved = studio.read_spec(experiment)
        return {**saved, "errors": studio.spec_errors(saved["spec"], experiment)}

    @tool(DESTRUCTIVE)
    def save_spec(experiment: str, spec: dict[str, Any], revision: str) -> dict:
        """
        Replace a spec experiment's JSON with this one, the whole spec. A spec that can't be
        read isn't saved. One with other problems is, and they're returned in "errors",
        each with "where" it is, like "managers[2] (rewards).cfg.height.fn".

        revision is the one read_spec returned, or the last save_spec. If the person has
        changed the spec since, nothing is saved: read it again and make your change to that.
        """
        return studio.save_spec(experiment, spec, revision)

    @tool(EDITS)
    async def check_build(experiment: str) -> dict:
        """
        Build the saved spec's environment once, with one env on the CPU, to find what only
        building it shows, like a link name the robot doesn't have. Takes a few seconds to a
        minute. Returns the observation and action sizes when it builds, or the error.
        """
        return await studio.check_build(experiment)

    @tool(READ_ONLY)
    async def describe_robot(experiment: str) -> dict:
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
        spec = studio.read_spec(experiment)["spec"]
        folder = studio.spec_folder(experiment)
        _, preview = await studio.previewer.robot(spec["scene"]["robot"], folder)
        links = [
            {"name": link["name"], "parent": link["parent"]}
            for link in preview["links"]
        ]
        sites = [
            {field: site[field] for field in SITE_FIELDS} for site in preview["sites"]
        ]
        ground_height = await studio.previewer.ground_height(spec, folder)
        return {
            "links": links,
            "joints": preview["joints"],
            "sites": sites,
            "ground_height": ground_height,
        }

    @tool(READ_ONLY)
    def list_robots(experiment: str) -> dict:
        """
        Robot models the spec can use. "built_in" come with Genesis, and "workspace" are the
        robot files in the workspace. Each has the "file" and "morph" for scene.robot.
        "bundled" come with the studio, and add_bundled_robot copies one into the workspace.
        """
        files = RobotFiles(studio.workspace, studio.spec_folder(experiment))
        return files.choices()

    @tool(EDITS)
    def add_bundled_robot(experiment: str, robot: str) -> dict:
        """
        Copy a robot that comes with the studio into the workspace, by its id from
        list_robots. Returns the "file" and "morph" to put in scene.robot.
        """
        files = RobotFiles(studio.workspace, studio.spec_folder(experiment))
        try:
            return files.add_bundled(robot)
        except KeyError as error:
            raise ToolError(error.args[0]) from None

    @tool(DESTRUCTIVE)
    def export_to_code(
        experiment: str, folder: str | None = None, overwrite: bool = False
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
        return studio.export_spec(experiment, folder, overwrite)

    """
    The catalog: what a spec can name
    """

    @tool(EDITS)
    def search_catalog(
        query: str = "",
        category: Literal[
            "manager",
            "reward",
            "termination",
            "observation",
            "event",
            "duration_event",
            "sensor",
            "pattern",
            "subterrain",
            "value",
            "morph",
            "option",
        ]
        | None = None,
        experiment: str | None = None,
    ) -> list[dict]:
        """
        Search what a spec can use, by words in its name, documentation or tags (like
        "posture", "contact" or "gait"): managers, MDP functions, sensors and their ray
        patterns, subterrains, value classes ($obj), robot file formats (morph) and
        simulation options. An empty query lists everything in the category. Give a spec
        experiment to include its own functions and imports. Use describe for an entry's
        settings. What's deprecated is left out. "event" also finds the "duration_event"
        ones, which last and only run on_interval.
        """
        catalog = catalog_for(experiment)
        entries = [
            {"name": name, "category": kind, "doc": info.doc}
            for kind, table in _tables(catalog).items()
            for name, info in table.items()
            if not info.deprecated
        ]
        entries += [
            {
                "name": name,
                "category": info.category,
                "doc": info.doc,
                "tags": info.tags,
            }
            for name, info in catalog.functions.items()
            if not info.deprecated
        ]
        categories = {category}
        if category == "event":
            categories.add("duration_event")
        if category in ("reward", "termination", "observation"):
            # Your own rewards, terminations and observations can't be told apart, so their
            # category is "any". They're found under all three.
            categories.add("any")
        words = query.lower().split()
        found = []
        for entry in entries:
            if category is not None and entry["category"] not in categories:
                continue
            searched = [entry["name"], entry["doc"], *entry.get("tags", [])]
            text = " ".join(searched).lower()
            has_every_word = all(word in text for word in words)
            if has_every_word:
                found.append(entry)
        return found

    @tool(EDITS)
    def describe(name: str, experiment: str | None = None) -> dict:
        """
        Anything from the catalog, by the name search_catalog gives, or "TerrainLayout" for
        scene.terrain's args: what it's for, and each of its settings with its JSON schema,
        its default and whether it's required. A setting with "x-ref" in its schema takes a
        {"$ref": ...} to one of those kinds.
        """
        catalog = catalog_for(experiment)
        tables = {
            **_tables(catalog),
            "function": catalog.functions,
            "terrain_layout": {"TerrainLayout": catalog.terrain_layout},
        }
        for kind, entries in tables.items():
            if name in entries:
                return {"name": name, "kind": kind, **entries[name].to_dict()}
        raise ToolError(f"there's nothing named '{name}' in the catalog")

    """
    Your own functions, in modules next to a spec
    """

    @tool(READ_ONLY)
    def read_code(experiment: str, module: str | None = None) -> dict:
        """
        The Python modules next to a spec, or one module's source. These hold the spec's
        own MDP functions, like a my_rewards module.
        """
        files = studio.code_files(experiment)
        if module is None:
            return {"folder": str(files.folder), "modules": files.modules()}
        return studio.read_code(experiment, module)

    @tool(DESTRUCTIVE)
    def write_code(
        experiment: str, module: str, source: str, revision: str | None = None
    ) -> dict:
        """
        Write a module next to a spec, and import it. Returns the error importing it raised,
        with its line, or the functions in it by name (like "my_rewards.stay_upright"),
        which the spec can then use in {"$fn": ...}, once the module is in its "imports".

        A function with settings is a dataclass that subclasses MdpFn, with each setting a
        field, and its docstring's last line naming its tags:

            @dataclass(kw_only=True, eq=False)
            class stay_upright(MdpFn):
                \"\"\"
                Reward for keeping the base level.

                Tags: posture
                \"\"\"

                limit: float = 0.3

                def __call__(self, env: GenesisEnv) -> torch.Tensor:
                    ...  # one value for each env: shape (num_envs,)

        revision is the one read_code returned, or the last write_code. Leave it out for a new
        module. If the person has changed the module since, nothing is written.
        """
        return studio.save_code(experiment, module, source, revision)

    @tool(EDITS)
    async def try_function(
        experiment: str,
        fn: dict[str, Any],
        joints: dict[str, float] | None = None,
    ) -> dict:
        """
        Run one MDP function once on the saved spec's robot, and return what it returned or
        the error it raised. fn is as in a spec: {"$fn": "my_rewards.stay_upright",
        "args": {...}}. joints poses the robot, in radians or metres by joint name; joints
        left out stay at their starting positions. The first try builds the environment,
        which takes a few seconds.
        """
        spec = studio.read_spec(experiment)["spec"]
        # You can try a function before the spec imports its module, so add the import for
        # this run, as the studio's Try it button does.
        module = function_module(fn)
        own_modules = studio.code_files(experiment).modules()
        imports = spec.get("imports", [])
        if module in own_modules and module not in imports:
            spec["imports"] = [*imports, module]
        return await studio.try_function(experiment, spec, fn, joints or {})

    """
    Training
    """

    @tool(EDITS)
    async def start_run(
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
        found = studio.experiment(experiment)
        # A spec can leave these out, and so can a train.py
        defaults = {
            "num_envs": TrainingSpec.num_envs,
            "max_iterations": TrainingSpec.max_iterations,
            **found.defaults,
        }
        run = studio.start_run(
            found.id,
            num_envs or defaults["num_envs"],
            max_iterations or defaults["max_iterations"],
            device,
        )
        return run.to_dict()

    @tool(READ_ONLY)
    async def list_runs(experiment: str | None = None) -> list[dict]:
        """Training runs, newest first, of one experiment or of all of them."""
        return [run.to_dict() for run in studio.runs.list_runs(experiment)]

    @tool(READ_ONLY)
    async def get_run(run_id: str, log_lines: int = 40) -> dict:
        """
        A run's status ("queued", "running", "completed", "failed", "stopped", or
        "interrupted" when the studio stopped while it ran), the iteration it's on and about
        how long it has left, and the last lines it printed. Also the paths of its videos,
        newest first, and its checkpoints, the latest last. Training only logs the mean
        reward and episode length once episodes start ending, which a very short run may
        not reach.
        """
        run = studio.run(run_id)
        log = studio.runs.log(run.id)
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

    @tool(DESTRUCTIVE)
    async def stop_run(run_id: str) -> dict:
        """Stop a run, or take it out of the queue. Its checkpoints so far are kept."""
        run = studio.run(run_id)
        await studio.runs.stop(run.id)
        return run.to_dict()

    @tool(READ_ONLY)
    def run_metrics(
        run_id: str, tags: list[str] | None = None, points: int = 20
    ) -> dict:
        """
        What a run has logged so far. For each tag: how many steps it has, its first, last,
        lowest and highest values, and about `points` evenly spaced [step, value] pairs.
        Leave tags out for the mean reward and episode length, plus every tag there is,
        grouped, like each reward and termination on its own under "Rewards" and
        "Terminations". A value of null was NaN or infinite, which means training diverged.
        """
        reader = studio.reader(studio.run(run_id))
        scalars = reader.scalars(list(tags or TRAINING_TAGS))
        metrics = {tag: _summary(pairs, points) for tag, pairs in scalars.items()}
        if tags:
            return {"metrics": metrics}
        return {"metrics": metrics, "tags": group_tags(reader.tags())}

    return mcp
