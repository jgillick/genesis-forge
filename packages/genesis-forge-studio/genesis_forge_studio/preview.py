"""
Previews of a spec, built by Genesis in other processes.

Genesis is slow to start and keeps global state, so it never runs in the server. One worker
process starts with the first preview and stays up, answering one request at a time. A slow
request reports its stages before its reply, and the studio shows them while it waits. These are
the kinds of request:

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

# How long a request can take. Building a robot compiles Genesis's kernels the first time, which
# can take minutes.
REQUEST_TIMEOUT_SEC = 600
# How long a function being tried can run. Most return right away, so one that takes this long is
# probably in an endless loop.
FUNCTION_TIMEOUT_SEC = 30
# The version of the cached previews' format. Raise it when the GLB or its metadata change, so
# previews cached in the old format aren't used.
PREVIEW_FORMAT = 4
# The parts of scene.robot that say where the robot is. The preview is built without them, and
# posed with them afterwards, so moving the robot doesn't rebuild it.
PLACEMENT_KEYS = ("pos", "quat")
# How many characters of the hash name a cached preview
CACHE_KEY_LENGTH = 20
# The longest reply the studio can read from the worker
MAX_REPLY_BYTES = 2**24

MM_PER_METRE = 1000
# Genesis measures in float32, so a robot that's already on the ground can measure a tiny bit
# off. Differences up to this many millimetres are ignored.
MEASURING_ERROR_MM = 1e-3
# How many decimals of a joint limit to keep. Genesis's float32 isn't precise beyond them.
LIMIT_DECIMALS = 6

# How much to show of a failed check's output, and of the traceback in it
CHECK_OUTPUT_LINES = 40
TRACEBACK_FRAMES = 6
# How much to show of what a function being tried prints, and of a value that isn't a tensor
MAX_PRINTED_CHARS = 4000
MAX_REPR_CHARS = 200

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
        #: The rays of each pattern asked for so far, by the pattern as JSON
        self._rays: dict[str, dict] = {}
        #: What the request being answered is doing, or None between requests
        self.stage: PreviewStage | None = None
        #: When that stage started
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
        metadata_path = self.cache_dir / f"{key}.json"
        is_cached = metadata_path.exists()
        if not is_cached:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            metadata = await self._request(
                "robot",
                key=key,
                robot=self._unplaced(robot),
                cwd=str(cwd),
                out=str(self.cache_dir / f"{key}.glb"),
            )
            # Write this after the GLB. It marks the preview as finished.
            write_text(metadata_path, json.dumps(metadata))
        return key, json.loads(metadata_path.read_text())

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
        # Give every movable joint a position, since a joint left out stays where the last pose
        # put it
        joints = [
            joint["name"]
            for joint in preview["joints"]
            if len(joint["dofs"]) == 1 and joint["type"] in ("revolute", "prismatic")
        ]
        pose = await self.pose(robot, cwd, self._default_pose(spec, joints))
        if pose["lowest"] is None:
            return None
        z = robot.get("pos", (0, 0, 0))[2]
        height_mm = (z - pose["lowest"]) * MM_PER_METRE
        # Without the subtraction, a tiny measuring error would add a whole millimetre
        return math.ceil(height_mm - MEASURING_ERROR_MM) / MM_PER_METRE

    @classmethod
    def _default_pose(cls, spec: dict, joints: list[str]) -> dict[str, float]:
        """
        The joints' positions in the spec's default_pos. A joint that no ActuatorManager covers is
        at 0. The frontend's defaultPose follows the same rules, so change both together.
        """
        pose = dict.fromkeys(joints, 0.0)
        for manager in spec.get("managers", []):
            args = manager.get("args", {})
            default_pos = args.get("default_pos")
            is_actuator_manager = manager.get("class") == "ActuatorManager"
            if not is_actuator_manager or default_pos is None:
                continue
            joint_patterns = args.get("joint_names", ".*")
            if isinstance(joint_patterns, str):
                joint_patterns = [joint_patterns]
            # A dict can be a tagged value, like {"$obj": "NoisyValue", ...}. Any other dict
            # holds positions by joint pattern.
            is_by_pattern = isinstance(default_pos, dict) and not any(
                key.startswith("$") for key in default_pos
            )
            positions = default_pos if is_by_pattern else {".*": default_pos}
            for joint in joints:
                is_covered = any(
                    cls._matches_joint(pattern, joint) for pattern in joint_patterns
                )
                if not is_covered:
                    continue
                position = cls._joint_position(positions, joint)
                if position is not None:
                    pose[joint] = position
        return pose

    @classmethod
    def _joint_position(cls, positions: dict[str, Any], joint: str) -> float | None:
        """A joint's position from the first pattern that matches it, or None if it has none."""
        for pattern, position in positions.items():
            is_match = cls._matches_joint(pattern, joint)
            if not is_match:
                continue
            if isinstance(position, dict):
                # A NoisyValue counts as the value it adds noise to
                position = position.get("args", {}).get("value")
            return float(position) if isinstance(position, (int, float)) else None
        return None

    @staticmethod
    def _matches_joint(pattern: str, joint: str) -> bool:
        return pattern == joint or re.fullmatch(pattern, joint) is not None

    def robot_glb(self, key: str) -> Path | None:
        """The GLB file of a preview that :meth:`robot` built, or None if there isn't one."""
        # Keys are hashes. A key with any other characters could be a path outside the cache.
        is_key = key.isalnum()
        if not is_key:
            return None
        path = self.cache_dir / f"{key}.glb"
        exists = path.is_file()
        return path if exists else None

    def robot_key(self, robot: dict, cwd: Path) -> str:
        """
        The name a robot's preview is cached under. It changes when the robot's settings or its
        files do, but not when the robot is placed somewhere else.
        """
        source = {"format": PREVIEW_FORMAT, "robot": self._unplaced(robot)}
        file = cwd / str(robot.get("file", ""))
        # A file from Genesis's own assets isn't in cwd. It never changes, so leave it out.
        is_own_file = file.is_file()
        if is_own_file:
            source["files"] = [
                (str(path), path.stat().st_mtime_ns) for path in model_files(file)
            ]
        text = json.dumps(source, sort_keys=True)
        return hashlib.sha1(text.encode()).hexdigest()[:CACHE_KEY_LENGTH]

    @staticmethod
    def _unplaced(robot: dict) -> dict:
        """The robot section without where it's placed, which is all a build needs."""
        return {key: value for key, value in robot.items() if key not in PLACEMENT_KEYS}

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
                "output": "\n".join(lines[-CHECK_OUTPUT_LINES:]),
            }

    async def shutdown(self) -> None:
        if self._process is not None and self._process.returncode is None:
            self._process.kill()
            await self._process.wait()

    async def _request(self, kind: str, **args: Any) -> Any:
        """
        Ask the worker for something, once it has answered the requests before.

        Args:
            kind: The kind of request, from the list at the top of this file.
            args: The arguments of the worker's function for it.

        Raises:
            PreviewError: If the worker reports an error, exits or takes too long.
        """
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
                    # The worker has exited. It may have crashed in Genesis's native code.
                    exit_code = await process.wait()
                    raise PreviewError(
                        f"the preview worker exited with code {exit_code}"
                    )
                reply = json.loads(line)
                if "stage" not in reply:
                    return reply
                self._set_stage(reply["stage"])
                if reply["stage"] == "running":
                    deadline = time.monotonic() + FUNCTION_TIMEOUT_SEC
        except ConnectionError as error:
            raise PreviewError(f"the preview worker stopped: {error}") from None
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
        """The worker process, started if it isn't running."""
        if self._process is None or self._process.returncode is not None:
            # A new worker imports and starts Genesis before it reads the request
            self._set_stage("starting")
            self._process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "genesis_forge_studio.preview", "--serve",
                cwd=NEUTRAL_FOLDER,
                env=self._worker_env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                # Genesis's own output goes to the studio's terminal, where its errors help
                stderr=None,
                limit=MAX_REPLY_BYTES,
            )  # fmt: skip
        return self._process

    @staticmethod
    def _worker_env() -> dict[str, str]:
        return {**os.environ, "PYTHONUNBUFFERED": "1"}


"""
The worker
"""


# Where the worker writes its stages and replies to the studio. It's None in the process that
# checks a spec, which has no studio to write to.
_replies: TextIO | None = None


def _report_stage(stage: PreviewStage) -> None:
    """Tell the studio what a slow request is doing."""
    if _replies is not None:
        _replies.write(json.dumps({"stage": stage}) + "\n")


def serve() -> None:
    """
    Answer the studio's requests until stdin closes. Each request is a line of JSON on stdin, and
    its stages and its reply are lines of JSON on stdout.
    """
    global _replies
    # Genesis and its compilers print to stdout too. Keep a copy of stdout for the replies, then
    # send everything else that's printed to stderr.
    stdout, stderr = 1, 2
    _replies = os.fdopen(os.dup(stdout), "w", buffering=1)
    os.dup2(stderr, stdout)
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
            handler = handlers[request["kind"]]
            reply = {"ok": True, "result": handler(**request["args"])}
        except (Exception, SystemExit) as error:
            # Report the error to the studio, and go on to the next request
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        _replies.write(json.dumps(reply) + "\n")


# The robot the worker built last, by its preview key. Only one is kept: Genesis can't free a
# scene, and the builder shows one robot at a time.
_built: dict[str, Any] = {}


def _robot_entity(key: str, robot: dict, cwd: str) -> Any:
    """
    The robot entity for ``key``. If it isn't the one built last, this builds a scene with only
    the robot in it, at the origin.
    """
    if key in _built:
        return _built[key]
    import genesis as gs

    from genesis_forge.spec.schema import RobotSpec

    _report_stage("building")
    spec = RobotSpec.from_dict(robot)
    os.chdir(cwd)
    scene = gs.Scene(show_viewer=False)
    morph_class = getattr(gs.morphs, spec.morph)
    entity = scene.add_entity(morph_class(file=spec.file, **spec.options))
    scene.build()
    _built.clear()
    _built[key] = entity
    return entity


def _one_dof_joints(robot: Any, positions: dict[str, float]) -> list[Any]:
    """The robot's joints that ``positions`` has a position for, leaving out a free base."""
    return [
        joint for joint in robot.joints if joint.n_dofs == 1 and joint.name in positions
    ]


def export_robot(key: str, robot: dict, cwd: str, out: str) -> dict:
    """
    Build the robot at the origin, write its GLB to ``out``, and describe its links, joints and
    sites.
    """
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
        # In the GLB, every link is a direct child of the scene, at its world pose. The tree of
        # links is in the metadata.
        glb.graph.update(
            frame_from=glb.graph.base_frame,
            frame_to=link.name,
            matrix=transform(pos, quat),
        )
        for index, vgeom in enumerate(link.vgeoms):
            mesh = vgeom.get_trimesh().copy()
            mesh.apply_transform(transform(vgeom.init_pos, vgeom.init_quat))
            mesh_name = f"{link.name}/{index}"
            glb.add_geometry(
                mesh,
                geom_name=mesh_name,
                node_name=mesh_name,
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
        dofs_idx = [int(dof) for dof in joint.dofs_idx_local]
        limits = []
        # A fixed joint has no dofs, and so no limits
        if dofs_idx:
            lower, upper = entity.get_dofs_limit(dofs_idx)
            pairs = torch.stack([lower, upper], dim=-1).reshape(-1, 2).tolist()
            limits = [[_joint_limit(value) for value in pair] for pair in pairs]
        joints.append(
            {
                "name": joint.name,
                "type": getattr(joint.type, "name", str(joint.type)).lower(),
                "link": joint.link.name,
                "dofs": dofs_idx,
                "limits": limits,
            }
        )
    # Genesis merges a URDF's links on fixed joints into their parents, unless links_to_keep
    # names them. List the merged links, so the builder can offer them for links_to_keep.
    merged = []
    morph = entity.morph
    if isinstance(morph, gs.morphs.URDF) and morph.merge_fixed_links:
        from genesis.ext import urdfpy
        from genesis.utils.misc import get_assets_dir

        # Genesis has already read a xacro file into a URDF object
        urdf = morph.file
        if not isinstance(urdf, urdfpy.URDF):
            urdf = urdfpy.URDF.load(os.path.join(get_assets_dir(), urdf))
        built_names = {link.name for link in entity.links}
        merged = [link.name for link in urdf.links if link.name not in built_names]
    return {
        "links": links,
        "merged_links": merged,
        "joints": joints,
        "sites": _sites(entity),
        "n_dofs": int(entity.n_dofs),
    }


def _joint_limit(value: float) -> float | None:
    """A joint limit for JSON, which has no infinity, so a joint without a limit gets None."""
    is_finite = math.isfinite(value)
    return round(value, LIMIT_DECIMALS) if is_finite else None


def _sites(entity: Any) -> list[dict]:
    """
    An MJCF robot's sites, to mount sensors on: each one's link, and its pose on that link.
    "problem" says why a sensor can't go on a site, like one on a free body that Genesis moves.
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
        except ValueError as error:
            problem = str(error)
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
    posed_joints = _one_dof_joints(entity, joints)
    if posed_joints:
        entity.set_dofs_position(
            [float(joints[joint.name]) for joint in posed_joints],
            dofs_idx_local=[joint.dofs_idx_local[0] for joint in posed_joints],
            zero_velocity=True,
        )
    links_pos = entity.get_links_pos().cpu().numpy()
    links_quat = entity.get_links_quat().cpu().numpy()
    # The collision shapes, not the visual meshes, are what touch the ground
    lowest = float(entity.get_AABB()[0, 2]) if entity.n_geoms else None
    return {
        "links": [
            {
                "name": link.name,
                "pos": links_pos[link.idx_local].tolist(),
                "quat": links_quat[link.idx_local].tolist(),
            }
            for link in entity.links
        ],
        "lowest": lowest,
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

    Returns:
        ``{"ok": True, "shape", "dtype", "value", "printed"}``, with the value for the one env.
        If the value has NaN or infinity in it, those are strings, and ``"non_finite"`` is True.
        An event returns no value, so it has ``"robot"`` instead: the robot's pose afterwards.

        If something failed, ``{"ok": False, "stage": "build" | "function", "error":
        {"message", "line"}}``.

    Args:
        spec: The whole spec.
        robot_key: Changes when the robot's own files do, so the environment is built again.
        cwd: The spec's folder, where its modules are.
        fn: The function, as ``{"$fn": ..., "args": ...}``.
        joints: The robot's pose, by joint name. Joints left out stay where a reset puts them.
    """
    import contextlib
    import io

    import torch

    from genesis_forge.managers.config import DurationEventMdpFn, EventMdpFn
    from genesis_forge.spec import Registry, SpecEnvironment
    from genesis_forge.spec.refs import Resolver

    from .code import error_report, forget_modules, function_module

    # Another spec's folder can have a module of the same name. Import from this folder only.
    global _code_folder
    if _code_folder is not None:
        sys.path.remove(_code_folder)
        forget_modules(Path(_code_folder))
    os.chdir(cwd)
    sys.path.insert(0, cwd)
    _code_folder = cwd
    forget_modules(Path(cwd))
    file = Path(cwd) / f"{function_module(fn)}.py"

    # Leave the imports out of the key. Importing another module doesn't change the environment,
    # so it can be reused.
    source = json.dumps([robot_key, cwd, {**spec, "imports": None}], sort_keys=True)
    key = hashlib.sha256(source.encode()).hexdigest()
    if key not in _tried:
        _tried.clear()
        _report_stage("building")
        try:
            env = SpecEnvironment(spec, num_envs=1)
            env.build()
        except (Exception, SystemExit) as error:
            return {"ok": False, "stage": "build", "error": error_report(error, file)}
        _tried[key] = env
    env = _tried[key]
    # The last function tried may have moved the robot
    env.reset()

    robot = env.robot
    placement = env.spec.scene.robot
    robot.set_pos([list(placement.pos)])
    robot.set_quat([list(placement.quat)])
    robot.zero_all_dofs_velocity()
    posed_joints = _one_dof_joints(robot, joints)
    if posed_joints:
        robot.set_dofs_position(
            [[float(joints[joint.name]) for joint in posed_joints]],
            dofs_idx_local=[joint.dofs_idx_local[0] for joint in posed_joints],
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
            # An event changes the robot rather than returning a value, so the robot's pose is
            # returned below instead
            if isinstance(function, DurationEventMdpFn):
                function.start(envs_idx)
                function.step(envs_idx)
                value = None
            elif isinstance(function, EventMdpFn):
                function(env, envs_idx)
                value = None
            else:
                value = function(env)
    except (Exception, SystemExit) as error:
        return {
            "ok": False,
            "stage": "function",
            "error": error_report(error, file),
            "printed": printed.getvalue()[-MAX_PRINTED_CHARS:],
        }

    result: dict[str, Any] = {
        "ok": True,
        "printed": printed.getvalue()[-MAX_PRINTED_CHARS:],
    }
    if value is None:
        result["robot"] = {
            "pos": robot.get_pos()[0].cpu().tolist(),
            "quat": robot.get_quat()[0].cpu().tolist(),
        }
    elif isinstance(value, torch.Tensor):
        result["shape"] = list(value.shape)
        result["dtype"] = str(value.dtype).removeprefix("torch.")
        # The first dimension is the number of envs. There's only one, so return its value.
        has_dimensions = value.dim() > 0
        env_value = value[0] if has_dimensions else value
        result["value"] = env_value.detach().cpu().tolist()
        has_non_finite = (
            value.is_floating_point() and not torch.isfinite(env_value).all()
        )
        if has_non_finite:
            # Turn NaN and infinity into the strings "NaN" and "Infinity", since JSON doesn't
            # have them. Python writes them as bare names, and parse_constant reads those names
            # back as strings.
            written = json.dumps(result["value"])
            result["value"] = json.loads(written, parse_constant=str)
            result["non_finite"] = True
    else:
        result["value"] = repr(value)[:MAX_REPR_CHARS]
        result["dtype"] = type(value).__name__
    return result


def pattern_rays(pattern: dict) -> dict:
    """The rays of a raycaster pattern given as ``{"type": "GridPattern", ...}``."""
    import genesis as gs

    options = dict(pattern)
    pattern_class = getattr(gs.sensors, options.pop("type"))
    rays = pattern_class(**options)
    return {
        "starts": rays.ray_starts.reshape(-1, 3).cpu().tolist(),
        "dirs": rays.ray_dirs.reshape(-1, 3).cpu().tolist(),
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
        # Each item's size, by manager id, for the builder's observation tables. A function's
        # output size can depend on the robot, so only a built environment has them.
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
    except (Exception, SystemExit) as error:
        return {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "where": getattr(error, "where", ""),
            "output": traceback.format_exc(limit=-TRACEBACK_FRAMES),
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
