"""Tools for your own functions, in modules next to a spec."""

from __future__ import annotations

from typing import Any

from ..code import function_module
from .tool_group import DESTRUCTIVE, EDITS, READ_ONLY, ToolGroup, tool


class CodeTools(ToolGroup):
    """Reading, writing and trying a spec's own MDP functions."""

    @tool(READ_ONLY)
    def read_code(self, experiment: str, module: str | None = None) -> dict:
        """
        The Python modules next to a spec, or one module's source. These hold the spec's
        own MDP functions, like a my_rewards module.
        """
        files = self.studio.code_files(experiment)
        if module is None:
            return {"folder": str(files.folder), "modules": files.modules()}
        return self.studio.read_code(experiment, module)

    @tool(DESTRUCTIVE)
    def write_code(
        self, experiment: str, module: str, source: str, revision: str | None = None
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

        An event subclasses EventMdpFn and takes (env, envs_idx). A curriculum function
        subclasses CurriculumMdpFn: with (env) it runs once per training iteration, and with
        (env, envs_idx) as episodes end. A condition, for a curriculum item's "when" or
        terrain_level's "promote" and "demote", subclasses MdpFn and takes (env,
        envs_idx=None). Without envs_idx it returns one bool, and with it, a bool tensor of
        shape (len(envs_idx),).

        revision is the one read_code returned, or the last write_code. Leave it out for a new
        module. If the person has changed the module since, nothing is written.
        """
        return self.studio.save_code(experiment, module, source, revision)

    @tool(EDITS)
    async def try_function(
        self,
        experiment: str,
        fn: dict[str, Any],
        joints: dict[str, float] | None = None,
    ) -> dict:
        """
        Run one MDP function once on the saved spec's robot, and return what it returned or
        the error it raised. An event returns the robot's pose afterwards, and a curriculum
        function the values it logs. fn is as in a spec: {"$fn": "my_rewards.stay_upright",
        "args": {...}}. joints poses the robot, in radians or metres by joint name; joints
        left out stay at their starting positions. The first try builds the environment,
        which takes a few seconds.
        """
        spec = self.studio.read_spec(experiment)["spec"]
        # You can try a function before the spec imports its module, so add the import for
        # this run, as the studio's Try it button does.
        module = function_module(fn)
        own_modules = self.studio.code_files(experiment).modules()
        imports = spec.get("imports", [])
        if module in own_modules and module not in imports:
            spec["imports"] = [*imports, module]
        return await self.studio.try_function(experiment, spec, fn, joints or {})
