"""Running one of your MDP functions in the preview worker, to see what it returns."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from genesis_forge.managers.config import (
    CurriculumMdpFn,
    DurationEventMdpFn,
    EventMdpFn,
)
from genesis_forge.managers.curriculum.config import CurriculumConfigItem
from genesis_forge.spec import Registry, SpecEnvironment, SpecError
from genesis_forge.spec.refs import Resolver, item_functions, iter_refs, split_method

from ..code import error_report, forget_modules, function_module
from .robot import one_dof_joints
from .stages import report_stage

# How much to show of what the function prints, and of a value that isn't a tensor
MAX_PRINTED_CHARS = 4000
MAX_REPR_CHARS = 200

# The environment built last for trying functions on, by a hash of its spec. Building one
# takes seconds, and trying a function again after changing its code doesn't change the spec.
# With it is the position and rotation its robot was built with.
_tried: dict[str, tuple[SpecEnvironment, torch.Tensor, torch.Tensor]] = {}

# The spec folder that the functions tried last were imported from
_code_folder: str | None = None


def try_function(
    spec: dict, robot_key: str, cwd: str, fn: dict, joints: dict[str, float]
) -> dict:
    """
    Build the spec's environment with one env (or reuse the last one), pose its robot, and
    run ``fn`` on it with its module imported afresh.

    Returns:
        ``{"ok": True, "shape", "dtype", "value", "printed"}``, with the value for the one env.
        If the value has NaN or infinity in it, those are strings, and ``"non_finite"`` is True.
        An event returns no value, so it has ``"robot"`` instead: the robot's pose afterwards.
        A curriculum function returns no value either, and has ``"changed"`` instead: the values
        it logs, by name.

        If something failed, ``{"ok": False, "stage": "build" | "function", "error":
        {"message", "line"}}``.

    Args:
        spec: The whole spec.
        robot_key: Changes when the robot's own files do, so the environment is built again.
        cwd: The spec's folder, where its modules are.
        fn: The function, as ``{"$fn": ..., "args": ...}``.
        joints: The robot's pose, by joint name. Joints left out stay where a reset puts them.
    """
    _import_only_from(cwd)
    file = Path(cwd) / f"{function_module(fn)}.py"
    try:
        env, built_pos, built_quat = _environment(spec, robot_key, cwd)
    except (Exception, SystemExit) as error:
        return {"ok": False, "stage": "build", "error": error_report(error, file)}
    # The last function tried may have moved the robot
    env.reset()
    _pose(env.robot, built_pos, built_quat, joints)

    printed = io.StringIO()
    try:
        report_stage("running")
        with contextlib.redirect_stdout(printed):
            described = _call(fn, spec, env)
    except (Exception, SystemExit) as error:
        return {
            "ok": False,
            "stage": "function",
            "error": error_report(error, file),
            "printed": printed.getvalue()[-MAX_PRINTED_CHARS:],
        }
    return {
        "ok": True,
        "printed": printed.getvalue()[-MAX_PRINTED_CHARS:],
        **described,
    }


def _import_only_from(folder: str) -> None:
    """
    Import modules from this spec's folder, read afresh, and no longer from the folder used last.
    Another spec's folder can have a module of the same name.
    """
    global _code_folder
    if _code_folder is not None:
        sys.path.remove(_code_folder)
        forget_modules(Path(_code_folder))
    os.chdir(folder)
    sys.path.insert(0, folder)
    _code_folder = folder
    forget_modules(Path(folder))


def _environment(
    spec: dict, robot_key: str, cwd: str
) -> tuple[SpecEnvironment, torch.Tensor, torch.Tensor]:
    """
    The spec's environment with one env, and the position and rotation its robot was built with.
    It's the one built last, if the spec is still the same.
    """
    # Leave the imports out of the key. Importing another module doesn't change the environment,
    # so it can be reused.
    source = json.dumps([robot_key, cwd, {**spec, "imports": None}], sort_keys=True)
    key = hashlib.sha256(source.encode()).hexdigest()
    if key not in _tried:
        _tried.clear()
        report_stage("building")
        env = SpecEnvironment(spec, num_envs=1)
        env.build()
        # Read these before a reset or a function moves the robot. The spec's own placement isn't
        # enough, since Genesis adds it to the base pose in an MJCF file.
        robot = env.robot
        _tried[key] = (env, robot.get_pos().clone(), robot.get_quat().clone())
    return _tried[key]


def _pose(
    robot: Any, pos: torch.Tensor, quat: torch.Tensor, joints: dict[str, float]
) -> None:
    """Put the robot's base here, at rest, with these joints at these positions."""
    robot.set_pos(pos)
    robot.set_quat(quat)
    robot.zero_all_dofs_velocity()
    posed_joints = one_dof_joints(robot, joints)
    if posed_joints:
        robot.set_dofs_position(
            [[float(joints[joint.name]) for joint in posed_joints]],
            dofs_idx_local=[joint.dofs_idx_local[0] for joint in posed_joints],
            zero_velocity=True,
        )


def _call(fn: dict, spec: dict, env: SpecEnvironment) -> dict:
    """Make the function, run it once, and describe what it returned or did, as JSON."""
    registry = Registry(spec.get("imports") or [])
    targets = env.ref_targets()
    functions = item_functions(env.spec)
    for ref in iter_refs(fn):
        target, _ = split_method(ref, functions)
        if target not in targets:
            raise SpecError(
                f"there's nothing in the experiment called '{ref}' that one function can use. "
                "Add it before you try this",
                "fn",
            )
    resolver = Resolver(registry, targets, env.num_envs, functions)
    function = resolver.decode(fn, None, "fn")
    envs_idx = torch.arange(env.num_envs, device=env.robot.get_pos().device)
    function.context(env)
    function.safe_build()
    function.reset(envs_idx)
    if isinstance(function, DurationEventMdpFn):
        function.start(envs_idx)
        function.step(envs_idx)
        return _described_pose(env.robot)
    if isinstance(function, EventMdpFn):
        function(env, envs_idx)
        return _described_pose(env.robot)
    if isinstance(function, CurriculumMdpFn):
        return _call_curriculum(function, env, envs_idx)
    needs_envs = _needs_envs(function.__call__)
    value = function(env, envs_idx) if needs_envs else function(env)
    return _described(value)


def _needs_envs(call: Callable[..., Any]) -> bool:
    """
    Whether a function can't be called without ``envs_idx``, like a condition that's only for
    terrain_level.
    """
    envs_idx = inspect.signature(call).parameters.get("envs_idx")
    return envs_idx is not None and envs_idx.default is inspect.Parameter.empty


def _call_curriculum(
    function: CurriculumMdpFn, env: SpecEnvironment, envs_idx: torch.Tensor
) -> dict:
    # It changes the environment's own settings, so the next try needs a new environment
    _tried.clear()
    runs_per_env = CurriculumConfigItem.is_per_env(function.__call__)
    if runs_per_env:
        function(env, envs_idx)
    else:
        function(env)
    values = function.logging_values()
    return {"changed": {name: float(value) for name, value in values.items()}}


def _described_pose(robot: Any) -> dict:
    """The robot's pose, as JSON."""
    pose = {
        "pos": robot.get_pos()[0].cpu().tolist(),
        "quat": robot.get_quat()[0].cpu().tolist(),
    }
    return {"robot": pose}


def _described(value: Any) -> dict:
    """What a function returned, as JSON."""
    if isinstance(value, torch.Tensor):
        return _described_tensor(value)
    return {"value": repr(value)[:MAX_REPR_CHARS], "dtype": type(value).__name__}


def _described_tensor(tensor: torch.Tensor) -> dict:
    # The first dimension is the number of envs. There's only one, so return its value.
    has_dimensions = tensor.dim() > 0
    env_value = tensor[0] if has_dimensions else tensor
    described = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "value": env_value.detach().cpu().tolist(),
    }
    has_non_finite = tensor.is_floating_point() and not torch.isfinite(env_value).all()
    if has_non_finite:
        # Turn NaN and infinity into the strings "NaN" and "Infinity", since JSON doesn't have
        # them. Python writes them as bare names, and parse_constant reads those names back as
        # strings.
        written = json.dumps(described["value"])
        described["value"] = json.loads(written, parse_constant=str)
        described["non_finite"] = True
    return described
