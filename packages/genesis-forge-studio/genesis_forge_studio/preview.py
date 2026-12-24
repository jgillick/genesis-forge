"""
Previews of a spec, built by Genesis in other processes.

Genesis is slow to start and keeps global state, so it never runs in the server. One worker
process starts with the first preview and stays up, answering one request at a time. A slow
one reports its stages first, which the studio shows while it waits:

- ``robot``: the robot as a GLB with a node per link, built at the origin, plus its link tree
  and joints.
- ``pose``: where every link of that robot is with its base and joints set, and its lowest
  point. The worker keeps the robot it built last, so this takes a millisecond.
- ``rays``: the rays of a raycaster pattern, in the sensor's frame.
- ``try``: one of your MDP functions, run on the spec's environment with the robot posed. The
  environment is kept, and your module imported afresh each time, so trying a change is quick.

Checking a spec builds the whole environment with the spec's own imports, which a long-lived
process would keep stale copies of, so each check runs in a fresh process::

    python -m genesis_forge_studio.preview --check spec.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal, TextIO

from .files import NEUTRAL_FOLDER, write_text
from .robots import model_files

# Building a robot compiles Genesis's kernels the first time, which can take minutes
REQUEST_TIMEOUT_SEC = 600
# A function being tried answers right away, unless it never will, like one with an endless loop
FUNCTION_TIMEOUT_SEC = 30
# Bumped when the GLB or its metadata change, so older cached previews aren't served
PREVIEW_FORMAT = 4
# The preview is built without these and then posed with them, so moving the robot doesn't
# rebuild it
PLACEMENT_KEYS = ("pos", "quat")

# What the worker is doing: loading Genesis, building a robot's scene, writing its meshes, or
# running a function being tried
PreviewStage = Literal["starting", "building", "exporting", "running"]


class PreviewError(Exception):
    """Genesis couldn't build the preview. The message is Genesis's, for showing as is."""


class Previewer:
    """
    The server's side of the preview worker: starts it, sends it requests, and caches robots.

    Args:
        cache_dir: Where robot previews are kept, by a hash of what they were built from.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._rays: dict[str, dict] = {}
        #: What the request being answered is doing, and since when, or None between requests
        self.stage: PreviewStage | None = None
        self.stage_at: float | None = None

    async def robot(self, robot: dict, cwd: Path) -> tuple[str, dict]:
        """
        The preview of a spec's ``scene.robot`` section: its cache key, for fetching the GLB,
        and its metadata.

        Args:
            robot: The spec's ``scene.robot`` section.
            cwd: The folder the robot's file is relative to, the spec's own.
        """
        key = self.robot_key(robot, cwd)
        meta_path = self.cache_dir / f"{key}.json"
        if not meta_path.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            meta = await self._request(
                "robot",
                key=key,
                robot=self._unplaced(robot),
                cwd=str(cwd),
                out=str(self.cache_dir / f"{key}.glb"),
            )
            # Written last, so a half-done preview is never taken for a finished one
            write_text(meta_path, json.dumps(meta))
        return key, json.loads(meta_path.read_text())

    async def pose(self, robot: dict, cwd: Path, joints: dict[str, float]) -> dict:
        """
        The robot placed where ``scene.robot`` says, with its joints at the given positions.

        Builds the robot first if the worker doesn't have it, which takes as long as a preview.

        Args:
            robot: The spec's ``scene.robot`` section.
            cwd: The folder the robot's file is relative to, the spec's own.
            joints: Positions by joint name, in radians or metres. Joints left out stay where
                    the last pose put them.

        Returns:
            ``{"links": [{"name", "pos", "quat"}, …], "lowest": z}``, with ``lowest`` the bottom
            of the robot's collision shapes, or None if it has none.
        """
        placement = {
            "pos": list(robot.get("pos", (0, 0, 0))),
            "quat": list(robot.get("quat", (1, 0, 0, 0))),
        }
        return await self._request(
            "pose",
            key=self.robot_key(robot, cwd),
            robot=self._unplaced(robot),
            cwd=str(cwd),
            joints=joints,
            **placement,
        )

    async def ground_height(self, spec: dict, cwd: Path) -> float | None:
        """
        The height ``scene.robot.pos`` needs for the robot to stand on the ground in its
        default_pos, worked out as the studio's Place on ground does.

        Args:
            spec: The whole spec, for its ActuatorManagers' default_pos.
            cwd: The folder the robot's file is relative to, the spec's own.

        Returns:
            The height, rounded up to the millimetre, or None if the robot has no collision
            shapes to stand on.
        """
        robot = spec["scene"]["robot"]
        _, preview = await self.robot(robot, cwd)
        # Every movable joint is given, since one left out stays where the last pose put it
        joints = [
            joint["name"]
            for joint in preview["joints"]
            if len(joint["dofs"]) == 1 and joint["type"] in ("revolute", "prismatic")
        ]
        pose = await self.pose(robot, cwd, self._default_pose(spec, joints))
        if pose["lowest"] is None:
            return None
        z = robot.get("pos", (0, 0, 0))[2]
        # Genesis measures in float32, so a robot that's already on the ground can measure a tiny
        # bit off. Subtract a micrometre so that doesn't round the height up by a millimetre.
        return math.ceil((z - pose["lowest"]) * 1000 - 1e-3) / 1000

    @staticmethod
    def _default_pose(spec: dict, joints: list[str]) -> dict[str, float]:
        """
        The joints' positions in the spec's default_pos, as the frontend's defaultPose reads
        them: each ActuatorManager's first matching pattern wins, a NoisyValue counts as its
        value, and a joint no manager covers is at 0.
        """

        def matches(pattern: str, name: str) -> bool:
            return pattern == name or re.fullmatch(pattern, name) is not None

        pose = dict.fromkeys(joints, 0.0)
        for manager in spec.get("managers", []):
            args = manager.get("args", {})
            value = args.get("default_pos")
            if manager.get("class") != "ActuatorManager" or value is None:
                continue
            patterns = args.get("joint_names", ".*")
            if isinstance(patterns, str):
                patterns = [patterns]
            # A dict of patterns, unless it's a tagged value like {"$obj": "NoisyValue", ...}
            tagged = isinstance(value, dict) and any(k.startswith("$") for k in value)
            entries = value if isinstance(value, dict) and not tagged else {".*": value}
            for name in joints:
                if not any(matches(p, name) for p in patterns):
                    continue
                for pattern, entry in entries.items():
                    if matches(pattern, name):
                        if isinstance(entry, dict):
                            entry = entry.get("args", {}).get("value")
                        if isinstance(entry, (int, float)):
                            pose[name] = float(entry)
                        break
        return pose

    def robot_glb(self, key: str) -> Path | None:
        path = self.cache_dir / f"{key}.glb"
        # Keys are hashes; anything else could reach outside the cache
        if not key.isalnum() or not path.is_file():
            return None
        return path

    def robot_key(self, robot: dict, cwd: Path) -> str:
        source = {"format": PREVIEW_FORMAT, "robot": self._unplaced(robot)}
        file = cwd / str(robot.get("file", ""))
        # A file from Genesis's own assets isn't in cwd, and doesn't change
        if file.is_file():
            source["files"] = [
                (str(path), path.stat().st_mtime_ns) for path in model_files(file)
            ]
        text = json.dumps(source, sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:20]

    @staticmethod
    def _unplaced(robot: dict) -> dict:
        """The robot section without where it's placed, which is all a build needs."""
        return {k: v for k, v in robot.items() if k not in PLACEMENT_KEYS}

    async def rays(self, pattern: dict) -> dict:
        """The ``starts`` and ``dirs`` of a raycaster pattern's rays, as lists of xyz."""
        key = json.dumps(pattern, sort_keys=True)
        if key not in self._rays:
            self._rays[key] = await self._request("rays", pattern=pattern)
        return self._rays[key]

    async def try_function(
        self, spec: dict, cwd: Path, fn: dict, joints: dict[str, float]
    ) -> dict:
        """
        Run one of your functions on the spec's robot as it's posed. The first try builds the
        environment, which takes seconds; trying again after changing only code reuses it.
        """
        return await self._request(
            "try",
            spec=spec,
            robot_key=self.robot_key(spec["scene"]["robot"], cwd),
            cwd=str(cwd),
            fn=fn,
            joints=joints,
        )

    async def check(self, spec_path: Path) -> dict:
        """
        Build the spec's environment with one env on the CPU, in its own process.

        Returns ``{"ok": True, "observations": …, "observation_items": …, "actions": …}``,
        or ``{"ok": False, "error": …}`` with the error and the end of the output.
        """
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "genesis_forge_studio.preview",
            "--check", str(spec_path),
            cwd=spec_path.parent,
            env=self._worker_env(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )  # fmt: skip
        try:
            output, _ = await asyncio.wait_for(
                process.communicate(), REQUEST_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            process.kill()
            return {"ok": False, "error": "building the environment timed out"}
        lines = output.decode(errors="replace").splitlines()
        # The result is the last line. The lines before it are Genesis's log output.
        try:
            return json.loads(lines[-1])
        except (IndexError, json.JSONDecodeError):
            return {
                "ok": False,
                "error": f"the check exited with code {process.returncode}",
                "output": "\n".join(lines[-40:]),
            }

    async def shutdown(self) -> None:
        if self._process is not None and self._process.returncode is None:
            self._process.kill()
            await self._process.wait()

    async def _request(self, kind: str, **args: Any) -> Any:
        async with self._lock:
            process = await self._worker()
            try:
                reply = await self._answer(process, {"kind": kind, "args": args})
            except BaseException:
                # The reply may still come, and the next request would take it for its own.
                # Stop the worker, so that request starts a new one.
                if process.returncode is None:
                    process.kill()
                self._process = None
                raise
            finally:
                self._set_stage(None)
        if not reply["ok"]:
            raise PreviewError(reply["error"])
        return reply["result"]

    async def _answer(self, process: asyncio.subprocess.Process, request: dict) -> dict:
        """
        Send the worker a request, and wait for its reply.

        Raises:
            PreviewError: If the worker exits or takes too long.
        """
        assert process.stdin is not None and process.stdout is not None
        deadline = time.monotonic() + REQUEST_TIMEOUT_SEC
        try:
            process.stdin.write((json.dumps(request) + "\n").encode())
            await process.stdin.drain()
            while True:
                time_left = deadline - time.monotonic()
                line = await asyncio.wait_for(process.stdout.readline(), time_left)
                if not line:
                    # It may have crashed in Genesis's native code
                    code = await process.wait()
                    raise PreviewError(f"the preview worker exited with code {code}")
                reply = json.loads(line)
                if "stage" not in reply:
                    return reply
                self._set_stage(reply["stage"])
                if reply["stage"] == "running":
                    deadline = time.monotonic() + FUNCTION_TIMEOUT_SEC
        except ConnectionError as e:
            raise PreviewError(f"the preview worker stopped: {e}") from None
        except asyncio.TimeoutError:
            if self.stage == "running":
                message = (
                    f"the function didn't finish in {FUNCTION_TIMEOUT_SEC} seconds"
                )
            else:
                message = "Genesis took too long to build the preview"
            raise PreviewError(message) from None

    def _set_stage(self, stage: PreviewStage | None) -> None:
        self.stage = stage
        self.stage_at = None if stage is None else time.time()

    async def _worker(self) -> asyncio.subprocess.Process:
        if self._process is None or self._process.returncode is not None:
            # Until it reads the request, it's importing and starting Genesis
            self._set_stage("starting")
            self._process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "genesis_forge_studio.preview", "--serve",
                cwd=NEUTRAL_FOLDER,
                env=self._worker_env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                # Genesis's own output goes to the studio's terminal, where its errors help
                stderr=None,
                limit=2**24,
            )  # fmt: skip
        return self._process

    @staticmethod
    def _worker_env() -> dict[str, str]:
        return {**os.environ, "PYTHONUNBUFFERED": "1"}


"""
The worker
"""


# The worker's channel to the studio, for its replies and the stages before them
_replies: TextIO | None = None


def _report_stage(stage: PreviewStage) -> None:
    """Tell the studio what a slow request is doing. Nothing to tell when checking a spec."""
    if _replies is not None:
        _replies.write(json.dumps({"stage": stage}) + "\n")


def serve() -> None:
    """Answer requests, one JSON line on stdin each, with JSON lines on stdout: its stages, then its reply."""
    global _replies
    # Genesis and the compilers under it print to stdout, so replies get a channel of their
    # own and everything else goes to stderr
    _replies = replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import genesis as gs

    gs.init(backend=gs.cpu, logging_level="warning")
    handlers = {
        "robot": export_robot,
        "pose": pose_robot,
        "rays": pattern_rays,
        "try": try_function,
    }
    for line in sys.stdin:
        request = json.loads(line)
        try:
            reply = {"ok": True, "result": handlers[request["kind"]](**request["args"])}
        except (
            Exception,
            SystemExit,
        ) as e:  # reported to the studio, and the worker keeps going
            reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        replies.write(json.dumps(reply) + "\n")


# The robot the worker built last, by its preview key. Only one is kept: Genesis can't free a
# scene, and the builder shows one robot at a time.
_built: dict[str, Any] = {}


def _robot_entity(key: str, robot: dict, cwd: str) -> Any:
    """The robot entity for ``key``, building a scene with only it, at the origin, if need be."""
    if key in _built:
        return _built[key]
    import genesis as gs

    from genesis_forge.spec.schema import RobotSpec

    _report_stage("building")
    spec = RobotSpec.from_dict(robot)
    os.chdir(cwd)
    scene = gs.Scene(show_viewer=False)
    entity = scene.add_entity(
        getattr(gs.morphs, spec.morph)(file=spec.file, **spec.options)
    )
    scene.build()
    _built.clear()
    _built[key] = entity
    return entity


def export_robot(key: str, robot: dict, cwd: str, out: str) -> dict:
    """Build the robot at the origin, write its GLB to ``out``, and describe its links."""
    import genesis as gs
    import numpy as np
    import torch
    import trimesh
    from genesis.utils.geom import quat_to_R

    entity = _robot_entity(key, robot, cwd)
    _report_stage("exporting")

    def transform(pos: Any, quat: Any) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = quat_to_R(np.asarray(quat, dtype=np.float64))
        matrix[:3, 3] = np.asarray(pos, dtype=np.float64)
        return matrix

    # A link's parent_idx counts across the whole scene
    local_idx = {link.idx: link.idx_local for link in entity.links}
    glb = trimesh.Scene()
    links = []
    for link in entity.links:
        pos = link.get_pos().cpu().numpy().reshape(-1)[:3]
        quat = link.get_quat().cpu().numpy().reshape(-1)[:4]
        # Links are siblings at their world poses; the tree is in the metadata instead
        glb.graph.update(
            frame_from=glb.graph.base_frame,
            frame_to=link.name,
            matrix=transform(pos, quat),
        )
        for i, vgeom in enumerate(link.vgeoms):
            mesh = vgeom.get_trimesh().copy()
            mesh.apply_transform(transform(vgeom.init_pos, vgeom.init_quat))
            glb.add_geometry(
                mesh,
                geom_name=f"{link.name}/{i}",
                node_name=f"{link.name}/{i}",
                parent_node_name=link.name,
            )
        links.append(
            {
                "name": link.name,
                "index": link.idx_local,
                "parent": local_idx.get(link.parent_idx, -1),
                "pos": pos.tolist(),
                "quat": quat.tolist(),
            }
        )
    glb.export(out, file_type="glb")

    joints = []
    for joint in entity.joints:
        dofs_idx = [int(i) for i in joint.dofs_idx_local]
        limits = []
        # A fixed joint has no dofs, and so no limits
        if dofs_idx:
            lower, upper = entity.get_dofs_limit(dofs_idx)
            limits = torch.stack([lower, upper], dim=-1).reshape(-1, 2).tolist()
        joints.append(
            {
                "name": joint.name,
                "type": getattr(joint.type, "name", str(joint.type)).lower(),
                "link": joint.link.name,
                "dofs": dofs_idx,
                # JSON has no infinity, so an unlimited dof gets None
                "limits": [
                    # Genesis keeps limits in float32, so drop the digits past its precision
                    [round(v, 6) if math.isfinite(v) else None for v in pair]
                    for pair in limits
                ],
            }
        )
    # A URDF's links on fixed joints are merged into their parents, unless links_to_keep
    # names them, so the builder lists those to pick from as well
    merged = []
    morph = entity.morph
    if isinstance(morph, gs.morphs.URDF) and morph.merge_fixed_links:
        from genesis.ext import urdfpy
        from genesis.utils.misc import get_assets_dir

        # A xacro file has already been read into a URDF object
        urdf = (
            morph.file
            if isinstance(morph.file, urdfpy.URDF)
            else urdfpy.URDF.load(os.path.join(get_assets_dir(), morph.file))
        )
        built = {link.name for link in entity.links}
        merged = [link.name for link in urdf.links if link.name not in built]
    return {
        "links": links,
        "merged_links": merged,
        "joints": joints,
        "sites": _sites(entity),
        "n_dofs": int(entity.n_dofs),
    }


def _sites(entity: Any) -> list[dict]:
    """
    An MJCF robot's sites, to mount sensors on: each one's link, and its pose on that link.
    A site no sensor can go on, like one on a free body Genesis moves, says why.
    """
    import genesis as gs

    from genesis_forge.mjcf import mjcf_sites

    if not isinstance(entity.morph, gs.morphs.MJCF):
        return []
    sites = []
    for site in mjcf_sites(entity).values():
        try:
            site.as_sensor_kwargs()
            problem = None
        except ValueError as e:
            problem = str(e)
        sites.append(
            {
                "name": site.name,
                "link": site.link_name,
                "pos": list(site.pos),
                "quat": list(site.quat),
                "problem": problem,
            }
        )
    return sites


def pose_robot(
    key: str,
    robot: dict,
    cwd: str,
    joints: dict[str, float],
    pos: list[float],
    quat: list[float],
) -> dict:
    """Place the robot's base and set its one-dof joints, then report its links and lowest point."""
    entity = _robot_entity(key, robot, cwd)
    entity.set_pos(pos)
    entity.set_quat(quat)
    movable = [j for j in entity.joints if j.n_dofs == 1 and j.name in joints]
    if movable:
        entity.set_dofs_position(
            [float(joints[j.name]) for j in movable],
            dofs_idx_local=[j.dofs_idx_local[0] for j in movable],
            zero_velocity=True,
        )
    links_pos = entity.get_links_pos().cpu().numpy()
    links_quat = entity.get_links_quat().cpu().numpy()
    return {
        "links": [
            {
                "name": link.name,
                "pos": links_pos[link.idx_local].tolist(),
                "quat": links_quat[link.idx_local].tolist(),
            }
            for link in entity.links
        ],
        # The collision shapes, not the visual meshes, are what touch the ground
        "lowest": float(entity.get_AABB()[0, 2]) if entity.n_geoms else None,
    }


# The environment built last for trying functions on, by a hash of its spec. Building one
# takes seconds, and trying a function again after changing its code doesn't change the spec.
_tried: dict[str, Any] = {}

# The spec folder that the functions tried last were imported from
_code_folder: str | None = None


def try_function(
    spec: dict, robot_key: str, cwd: str, fn: dict, joints: dict[str, float]
) -> dict:
    """
    Build the spec's environment with one env (or reuse the last one), pose its robot, and
    run ``fn`` on it with its module imported afresh.

    Returns ``{"ok": True, "shape", "dtype", "value", "printed"}`` with the value for the one
    env, and ``"non_finite": True`` if it has NaN or infinity in it, named as strings; or
    ``{"ok": False, "stage": "build" | "function", "error": {"message", "line"}}``.

    Args:
        spec: The whole spec.
        robot_key: Changes when the robot's own files do, so the environment is built again.
        cwd: The spec's folder, where its modules are.
        fn: The function, as ``{"$fn": ..., "args": ...}``.
        joints: The robot's pose, by joint name. Joints left out are where a reset puts them.
    """
    import contextlib
    import io

    import torch

    from genesis_forge.managers.config import DurationEventMdpFn, EventMdpFn
    from genesis_forge.spec import Registry, SpecEnvironment
    from genesis_forge.spec.refs import Resolver

    from .code import error_report, forget_modules

    # Another spec's folder can have a module of the same name, so only this one is searched
    global _code_folder
    if _code_folder is not None:
        sys.path.remove(_code_folder)
        forget_modules(Path(_code_folder))
    os.chdir(cwd)
    sys.path.insert(0, cwd)
    _code_folder = cwd
    forget_modules(Path(cwd))
    module = str(fn.get("$fn", "")).rpartition(".")[0]
    file = Path(cwd) / f"{module}.py"

    # The imports are left out of the key, so adding the one being written keeps the env
    key = hashlib.sha256(
        json.dumps([robot_key, cwd, {**spec, "imports": None}], sort_keys=True).encode()
    ).hexdigest()
    if key not in _tried:
        _tried.clear()
        _report_stage("building")
        try:
            env = SpecEnvironment(spec, num_envs=1)
            env.build()
        except (Exception, SystemExit) as e:  # reported to the editor
            return {"ok": False, "stage": "build", "error": error_report(e, file)}
        _tried[key] = env
    env = _tried[key]
    # The last function tried may have moved the robot
    env.reset()

    robot = env.robot
    placement = env.spec.scene.robot
    robot.set_pos([list(placement.pos)])
    robot.set_quat([list(placement.quat)])
    movable = [j for j in robot.joints if j.n_dofs == 1 and j.name in joints]
    robot.zero_all_dofs_velocity()
    if movable:
        robot.set_dofs_position(
            [[float(joints[j.name]) for j in movable]],
            dofs_idx_local=[j.dofs_idx_local[0] for j in movable],
            zero_velocity=True,
        )

    printed = io.StringIO()
    try:
        _report_stage("running")
        with contextlib.redirect_stdout(printed):
            registry = Registry(spec.get("imports") or [])
            resolver = Resolver(registry, env.ref_targets(), env.num_envs)
            function = resolver.decode(fn, None, "fn")
            envs_idx = torch.arange(env.num_envs, device=robot.get_pos().device)
            function.context(env)
            function.safe_build()
            function.reset(envs_idx)
            # Events, resets among them, act rather than return a value: what they did shows
            # in the robot afterwards
            if isinstance(function, DurationEventMdpFn):
                function.start(envs_idx)
                function.step(envs_idx)
                value = None
            elif isinstance(function, EventMdpFn):
                function(env, envs_idx)
                value = None
            else:
                value = function(env)
    except (Exception, SystemExit) as e:  # reported to the editor
        return {
            "ok": False,
            "stage": "function",
            "error": error_report(e, file),
            "printed": printed.getvalue()[-4000:],
        }

    result: dict[str, Any] = {"ok": True, "printed": printed.getvalue()[-4000:]}
    if value is None:
        result["robot"] = {
            "pos": robot.get_pos()[0].cpu().tolist(),
            "quat": robot.get_quat()[0].cpu().tolist(),
        }
    elif isinstance(value, torch.Tensor):
        result["shape"] = list(value.shape)
        result["dtype"] = str(value.dtype).removeprefix("torch.")
        # The first dimension is the number of envs. There's only one, so return its value.
        first = value[0] if value.dim() else value
        result["value"] = first.detach().cpu().tolist()
        if value.is_floating_point() and not torch.isfinite(first).all():
            # JSON has no NaN or infinity, so the studio couldn't send them on: they're
            # written out as NaN and Infinity, then read back as those names
            result["value"] = json.loads(
                json.dumps(result["value"]), parse_constant=str
            )
            result["non_finite"] = True
    else:
        result["value"] = repr(value)[:200]
        result["dtype"] = type(value).__name__
    return result


def pattern_rays(pattern: dict) -> dict:
    """The rays of a raycaster pattern given as ``{"type": "GridPattern", ...}``."""
    import genesis as gs

    args = dict(pattern)
    built = getattr(gs.sensors, args.pop("type"))(**args)
    return {
        "starts": built.ray_starts.reshape(-1, 3).cpu().tolist(),
        "dirs": built.ray_dirs.reshape(-1, 3).cpu().tolist(),
    }


def check(spec_path: Path) -> dict:
    """Build the spec's environment with one env, reporting what it built or why it couldn't."""
    import traceback

    try:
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
        observations = {
            manager.name: int(manager.observation_space.shape[-1])
            for manager in env.managers["observation"]
        }
        # Each item's size, by manager id, for the builder's observation tables. Only a build
        # knows them, since a function's output size can depend on the robot.
        observation_items = {
            manager_id: manager.item_sizes
            for manager_id, manager in env.managers_by_id.items()
            if manager in env.managers["observation"]
        }
        return {
            "ok": True,
            "actions": int(env.action_space.shape[-1]),
            "observations": observations,
            "observation_items": observation_items,
        }
    except (Exception, SystemExit) as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "where": getattr(e, "where", ""),
            "output": traceback.format_exc(limit=-6),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build previews of a spec with Genesis."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="answer requests on stdin")
    mode.add_argument("--check", type=Path, metavar="SPEC", help="build a spec's env")
    args = parser.parse_args()
    if args.serve:
        serve()
    else:
        print(json.dumps(check(args.check)))


if __name__ == "__main__":
    main()
