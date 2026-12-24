"""The server's side of the previews: it starts the processes that run Genesis, and asks them."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from ..files import NEUTRAL_FOLDER, write_text
from ..robots import model_files
from .default_pose import default_pose
from .stages import PreviewStage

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
# How much to show of the output of a check that crashed
CHECK_OUTPUT_LINES = 40

MM_PER_METRE = 1000
# Genesis measures in float32, so a robot that's already on the ground can measure a tiny bit
# off. Differences up to this many millimetres are ignored.
MEASURING_ERROR_MM = 1e-3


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
        pose = await self.pose(robot, cwd, default_pose(spec, joints))
        if pose["lowest"] is None:
            return None
        z = robot.get("pos", (0, 0, 0))[2]
        height_mm = (z - pose["lowest"]) * MM_PER_METRE
        # Without the subtraction, a tiny measuring error would add a whole millimetre
        return math.ceil(height_mm - MEASURING_ERROR_MM) / MM_PER_METRE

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
            kind: The kind of request, from the list at the top of the preview package.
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

    @staticmethod
    def _read_message(line: bytes) -> dict | None:
        """
        A line from the worker, or None if it isn't one of the worker's messages. Genesis and
        its libraries can print while they're imported, before the worker keeps stdout to itself.
        """
        try:
            message = json.loads(line)
        except ValueError:
            return None
        return message if isinstance(message, dict) else None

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
                reply = self._read_message(line)
                if reply is None:
                    continue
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
