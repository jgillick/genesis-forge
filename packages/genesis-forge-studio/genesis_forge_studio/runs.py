"""Launching training runs, one at a time, and keeping track of them."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import signal
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from genesis_forge.spec import SpecError

from .files import write_text
from .workspace import Experiment, Workspace, complete_spec

logger = logging.getLogger(__name__)

RunStatus = Literal[
    "queued", "running", "completed", "failed", "stopped", "interrupted"
]
ACTIVE_STATUSES = ("queued", "running")

# What a running run is doing before its first iteration, which can take minutes
RunStage = Literal["loading", "building", "first_iteration"]

# How many lines of output each run keeps in memory; the whole log is also written to a file
LOG_BUFFER_LINES = 5000

# How long a stopped run gets to exit before it's killed
STOP_TIMEOUT_SEC = 10
# How often to check whether the training process has exited
EXIT_CHECK_SEC = 0.1
# How long to keep reading output after training exits, before stopping what it left running
LAST_OUTPUT_SEC = 2

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# rsl_rl prints this at the top of every iteration's summary, counting from 0
ITERATION_RE = re.compile(r"Learning iteration (\d+)/(\d+)")
ETA_RE = re.compile(r"ETA:\s*([0-9:.]+)")
# rsl_rl's checkpoints, by the iteration they were saved at
CHECKPOINT_RE = re.compile(r"model_(\d+)\.pt")
# The lines that start each stage. The examples' train.py and the studio's both print where
# they log to before building the environment, and rsl_rl describes its models once it's built.
# "Actor MLP" is how rsl_rl before 3.0 says it.
STAGE_RES: dict[RunStage, re.Pattern] = {
    "building": re.compile(r"^Logging to:"),
    "first_iteration": re.compile(r"Resolved observation sets|Actor Model|Actor MLP"),
}


def parse_progress(line: str) -> dict:
    """
    The progress a line of training output reports, if any: the iteration, its total, the ETA,
    or the stage it's reached before the first iteration.
    """
    line = ANSI_RE.sub("", line)
    if match := ITERATION_RE.search(line):
        return {
            "iteration": int(match.group(1)) + 1,
            "total_iterations": int(match.group(2)),
        }
    if match := ETA_RE.search(line):
        return {"eta": match.group(1)}
    for stage, pattern in STAGE_RES.items():
        if pattern.search(line):
            return {"stage": stage}
    return {}


@dataclass
class Run:
    id: str
    experiment_id: str
    experiment_kind: str
    name: str
    log_dir: str
    num_envs: int
    max_iterations: int
    device: str
    status: RunStatus = "queued"
    command: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    exit_code: int | None = None
    iteration: int = 0
    total_iterations: int | None = None
    eta: str | None = None
    #: Until the first iteration, and when it got there, so the page can say how long it's taken
    stage: RunStage | None = None
    stage_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def trained_with(self) -> dict:
        """
        What the run trained with, from its log directory: the spec it copied there, its seed,
        the state of each git repository rsl_rl recorded, and its checkpoints.
        """
        log_dir = Path(self.log_dir)
        spec_file = log_dir / "spec.json"
        spec = None
        seed = None
        if spec_file.is_file():
            spec = json.loads(spec_file.read_text(encoding="utf-8"))
            try:
                spec = complete_spec(spec)
                seed = spec["training"]["cfg"].get("seed")
            except SpecError:
                # From another version of Genesis Forge. It's still worth showing.
                pass

        # rsl_rl writes one file per repository: its commit, `git status`, then `git diff`
        repos = []
        for diff in sorted((log_dir / "git").glob("*.diff")):
            text = diff.read_text(errors="replace")
            sections = dict(
                re.findall(
                    r"^--- git (\w+) ---\n(.*?)(?=^--- git \w+ ---$|\Z)",
                    text,
                    re.M | re.S,
                )
            )
            status = sections.get("status", "")
            branch = re.search(r"^On branch (.+)$", status, re.M)
            repos.append(
                {
                    "name": diff.stem,
                    "commit": sections.get("commit", "").strip() or None,
                    "branch": branch.group(1) if branch else None,
                    # Changed or new files mean the commit alone doesn't reproduce it
                    "changed": [
                        line.split(":", 1)[-1].strip()
                        for line in status.splitlines()
                        if line.startswith("\t")
                    ],
                }
            )

        checkpoints = sorted(
            (int(m.group(1)), path.name)
            for path in log_dir.glob("model_*.pt")
            if (m := CHECKPOINT_RE.fullmatch(path.name))
        )
        return {
            "log_dir": str(log_dir),
            "spec": spec,
            "seed": seed,
            "git": repos,
            "checkpoints": [{"iteration": i, "file": name} for i, name in checkpoints],
        }

    @classmethod
    def from_dict(cls, data: dict) -> Run:
        fields = cls.__dataclass_fields__
        return cls(**{key: value for key, value in data.items() if key in fields})


class RunLog:
    """A run's output: the latest lines in memory, numbered so a reader can ask for what's new."""

    def __init__(self, path: Path):
        self.path = path
        self.lines: deque[str] = deque(maxlen=LOG_BUFFER_LINES)
        self.count = 0

    def append(self, line: str) -> None:
        self.lines.append(line)
        self.count += 1
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as error:
            # The disk may be full. The line is still in memory, and training can go on.
            logger.warning("Couldn't write to %s: %s", self.path, error)

    def since(self, after: int, limit: int = 500) -> tuple[list[str], int]:
        """The lines after line number ``after``, at most the last ``limit`` of them, and the new count."""
        if not self.lines and self.path.exists():
            # A run from before the studio restarted: read its file back
            with self.path.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    self.lines.append(line.rstrip("\n"))
                    self.count += 1
        new = min(self.count - after, len(self.lines))
        if new <= 0:
            return [], self.count
        return list(self.lines)[-min(new, limit) :], self.count


class RunManager:
    """
    Runs experiments one at a time, since they share one GPU, and queues the rest.

    The run index is saved in ``<workspace>/.studio/runs.json``, so runs are listed again after
    the studio restarts. A run that was going when it stopped is marked ``interrupted``.
    """

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.index_path = workspace.state_dir / "runs.json"
        self.log_dir = workspace.state_dir / "logs"
        self.runs: dict[str, Run] = {}
        self.logs: dict[str, RunLog] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._process: asyncio.subprocess.Process | None = None
        self._running_id: str | None = None
        self._stopping: set[str] = set()
        #: True once the studio is closing, so no other run starts
        self._closing = False
        self._worker: asyncio.Task | None = None
        self._load()

    """
    Lifecycle
    """

    def start(self) -> None:
        self._worker = asyncio.get_running_loop().create_task(self._work())

    async def shutdown(self) -> None:
        """Stop the run that's going, so it isn't left training with nothing watching it."""
        self._closing = True
        if self._running_id is not None:
            await self.stop(self._running_id)
            # Let the worker record how the run ended
            deadline = time.monotonic() + LAST_OUTPUT_SEC + 1
            while self._running_id is not None and time.monotonic() < deadline:
                await asyncio.sleep(EXIT_CHECK_SEC)
        if self._worker is not None:
            self._worker.cancel()

    """
    Runs
    """

    def list_runs(self, experiment_id: str | None = None) -> list[Run]:
        runs = [
            r for r in self.runs.values() if experiment_id in (None, r.experiment_id)
        ]
        return sorted(runs, key=lambda r: r.created_at, reverse=True)

    def get(self, run_id: str) -> Run:
        return self.runs[run_id]

    def log(self, run_id: str) -> RunLog:
        if run_id not in self.logs:
            self.logs[run_id] = RunLog(self.log_dir / f"{run_id}.log")
        return self.logs[run_id]

    def create(
        self, experiment: Experiment, num_envs: int, max_iterations: int, device: str
    ) -> Run:
        if experiment.unsupported:
            raise ValueError(
                f"{experiment.name} can't be run: {experiment.unsupported}"
            )
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        if experiment.kind == "code":
            if shutil.which("uv") is None:
                raise ValueError(
                    "Training a code experiment needs uv, which runs it with its own "
                    "packages. Install it from https://docs.astral.sh/uv/"
                )
            # train.py clears logs/<exp_name> when it starts, so every run gets its own name
            exp_name = f"studio-{run_id}"
            log_dir = experiment.path / "logs" / exp_name
            # An exported project has no lock file until it's first synced
            frozen = ["--frozen"] if (experiment.path / "uv.lock").exists() else []
            command = [
                "uv", "run", *frozen, "--directory", str(experiment.path),
                "python", "train.py",
                "--num_envs", str(num_envs),
                "--max_iterations", str(max_iterations),
                "--device", device,
                "--exp_name", exp_name,
            ]  # fmt: skip
        else:
            log_dir = (
                self.workspace.state_dir / "runs" / self._slug(experiment.name) / run_id
            )
            # Train a copy, so editing the spec while this waits in the queue doesn't change
            # what it trains
            spec_copy = log_dir / "spec.json"
            log_dir.mkdir(parents=True)
            shutil.copyfile(experiment.path, spec_copy)
            command = [
                sys.executable, "-m", "genesis_forge_studio.train_spec", str(spec_copy),
                "--log_dir", str(log_dir),
                "--num_envs", str(num_envs),
                "--max_iterations", str(max_iterations),
                "--device", device,
            ]  # fmt: skip
        run = Run(
            id=run_id,
            experiment_id=experiment.id,
            experiment_kind=experiment.kind,
            name=experiment.name,
            log_dir=str(log_dir),
            num_envs=num_envs,
            max_iterations=max_iterations,
            total_iterations=max_iterations,
            device=device,
            command=command,
        )
        self.runs[run_id] = run
        self._save()
        self._queue.put_nowait(run_id)
        return run

    async def stop(self, run_id: str) -> Run:
        run = self.runs[run_id]
        if run.status == "queued":
            # The worker skips it when it comes up in the queue
            self._finish(run, "stopped", None)
        elif run.status == "running" and self._running_id == run_id and self._process:
            self._stopping.add(run_id)
            process = self._process
            self._signal_group(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self._wait_for_exit(process), STOP_TIMEOUT_SEC)
            except asyncio.TimeoutError:
                self._signal_group(process.pid, signal.SIGKILL)
        return run

    """
    Running
    """

    async def _work(self) -> None:
        while not self._closing:
            run_id = await self._queue.get()
            run = self.runs.get(run_id)
            if run is None or run.status != "queued":
                continue
            try:
                await self._execute(run)
            except Exception as e:  # keep the queue going whatever one run does
                logger.exception("Run %s failed in the studio", run.id)
                self.log(run.id).append(
                    f"[studio] the run failed in the studio: {type(e).__name__}: {e}"
                )
                self._finish(run, "failed", None)

    async def _execute(self, run: Run) -> None:
        experiment = self.workspace.experiment(run.experiment_id)
        log = self.log(run.id)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        if experiment.kind == "code":
            # The studio's own venv; a code experiment uses the one in its folder
            env.pop("VIRTUAL_ENV", None)
        repo = self.workspace.repo_root
        if repo is not None:
            # Each example's venv holds its own non-editable copy of genesis-forge, so put this
            # checkout's packages first, the same as scripts/smoke_examples.py does
            env["PYTHONPATH"] = os.pathsep.join(
                [
                    str(repo / "packages" / "genesis-forge"),
                    str(repo / "packages" / "genesis-forge-runtime"),
                    env.get("PYTHONPATH", ""),
                ]
            )
        cwd = experiment.path if experiment.kind == "code" else experiment.path.parent

        log.append(f"[studio] $ {' '.join(run.command)}")
        process = await asyncio.create_subprocess_exec(
            *run.command,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            # Its own process group, so stopping it also stops what uv starts
            start_new_session=True,
            limit=2**20,
        )
        if run.status != "queued":
            # It was stopped while it was starting, and is already marked as such
            self._signal_group(process.pid, signal.SIGKILL)
            await process.wait()
            return
        self._process = process
        self._running_id = run.id
        run.status = "running"
        run.started_at = run.stage_at = time.time()
        run.stage = "loading"
        self._save()

        reading = asyncio.create_task(self._read_output(run, process))
        exiting = asyncio.create_task(self._wait_for_exit(process))
        try:
            await asyncio.wait({reading, exiting}, return_when=asyncio.FIRST_COMPLETED)
            if reading.done():
                # Raises what stopped the reading, if anything did
                reading.result()
            exit_code = await exiting
            # Something training started, like TensorBoard, can still be running and holding the
            # output open. Read what's left for a moment, then stop it, so the next run can start.
            await asyncio.wait({reading}, timeout=LAST_OUTPUT_SEC)
        finally:
            # This also runs when the output can't be read, like a line over the limit. Training
            # must not go on unwatched after the run is marked failed.
            self._signal_group(process.pid, signal.SIGKILL)
            reading.cancel()
            exiting.cancel()

        if run.id in self._stopping:
            status: RunStatus = "stopped"
        else:
            status = "completed" if exit_code == 0 else "failed"
        log.append(f"[studio] exited with code {exit_code}")
        self._finish(run, status, exit_code)

    async def _read_output(self, run: Run, process: asyncio.subprocess.Process) -> None:
        """Log what a run prints, and update its progress from it, until the output ends."""
        assert process.stdout is not None
        log = self.log(run.id)
        while line := await process.stdout.readline():
            text = ANSI_RE.sub("", line.decode(errors="replace").rstrip())
            log.append(text)
            progress = parse_progress(text)
            if "stage" in progress:
                # Only before the first iteration, whatever the training prints later
                if run.iteration:
                    del progress["stage"]
                else:
                    run.stage_at = time.time()
            if "iteration" in progress:
                # Its stages are over
                progress["stage"] = run.stage_at = None
            for key, value in progress.items():
                setattr(run, key, value)
            if progress.keys() & {"iteration", "stage"}:
                self._save()

    @staticmethod
    async def _wait_for_exit(process: asyncio.subprocess.Process) -> int:
        """
        Wait for the training process itself, and return its exit code. On some versions of
        Python, ``process.wait()`` also waits for everything the process started.
        """
        while process.returncode is None:
            await asyncio.sleep(EXIT_CHECK_SEC)
        return process.returncode

    def _finish(self, run: Run, status: RunStatus, exit_code: int | None) -> None:
        run.status = status
        run.exit_code = exit_code
        run.ended_at = time.time()
        if self._running_id == run.id:
            self._running_id = None
            self._process = None
        self._stopping.discard(run.id)
        self._save()

    """
    The index
    """

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            runs = [
                Run.from_dict(data) for data in json.loads(self.index_path.read_text())
            ]
        except (ValueError, TypeError, AttributeError) as e:
            # A broken index shouldn't keep the studio from starting; it's kept to look at
            bad = self.index_path.with_suffix(".json.bad")
            self.index_path.replace(bad)
            logger.warning(
                "Couldn't read %s (%s); it was moved to %s", self.index_path, e, bad
            )
            return
        for run in runs:
            if run.status in ACTIVE_STATUSES:
                run.status = "interrupted"
            self.runs[run.id] = run

    def _save(self) -> None:
        data = [run.to_dict() for run in self.list_runs()]
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            write_text(self.index_path, json.dumps(data, indent=2))
        except OSError as error:
            # The disk may be full. The runs are still in memory, and the next change tries again.
            logger.warning("Couldn't save the list of runs: %s", error)

    @staticmethod
    def _slug(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "spec"

    @staticmethod
    def _signal_group(pid: int, sig: signal.Signals) -> None:
        """
        Signal a run's process and everything it started. The run is started in a group of its
        own, whose id is the process's, and the group can outlive the process.
        """
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            # Nothing is left. macOS says "not permitted" when all that's left has exited.
            pass
