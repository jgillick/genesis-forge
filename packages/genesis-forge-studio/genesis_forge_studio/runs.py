"""Launching training runs, one at a time, and keeping track of them."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import signal
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from genesis_forge.spec import upgrade

from .workspace import Experiment, Workspace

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
        # Brought up to date, so it compares with the spec as the studio shows it now
        spec = (
            upgrade(json.loads(spec_file.read_text())) if spec_file.is_file() else None
        )
        seed = ((spec or {}).get("training") or {}).get("cfg", {}).get("seed")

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
        with self.path.open("a") as f:
            f.write(line + "\n")

    def since(self, after: int, limit: int = 500) -> tuple[list[str], int]:
        """The lines after line number ``after``, at most the last ``limit`` of them, and the new count."""
        if not self.lines and self.path.exists():
            # A run from before the studio restarted: read its file back
            with self.path.open() as f:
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
        self._worker: asyncio.Task | None = None
        self._load()

    """
    Lifecycle
    """

    def start(self) -> None:
        self._worker = asyncio.get_running_loop().create_task(self._work())

    async def shutdown(self) -> None:
        """Stop the run that's going, so it isn't left training with nothing watching it."""
        if self._running_id is not None:
            await self.stop(self._running_id)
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
            command = [
                sys.executable, "-m", "genesis_forge_studio.train_spec", str(experiment.path),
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
                await asyncio.wait_for(process.wait(), STOP_TIMEOUT_SEC)
            except asyncio.TimeoutError:
                self._signal_group(process.pid, signal.SIGKILL)
        return run

    """
    Running
    """

    async def _work(self) -> None:
        while True:
            run_id = await self._queue.get()
            run = self.runs.get(run_id)
            if run is None or run.status != "queued":
                continue
            try:
                await self._execute(run)
            except Exception as e:  # keep the queue going whatever one run does
                self.log(run.id).append(f"[studio] the run failed in the studio: {e}")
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

        assert process.stdout is not None
        try:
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
        except BaseException:
            # Whatever stopped the reading (a line over the limit, a log that can't be
            # written), the training mustn't go on unwatched after the run is marked failed
            self._signal_group(process.pid, signal.SIGKILL)
            await process.wait()
            raise

        exit_code = await process.wait()
        if run.id in self._stopping:
            status: RunStatus = "stopped"
        else:
            status = "completed" if exit_code == 0 else "failed"
        log.append(f"[studio] exited with code {exit_code}")
        self._finish(run, status, exit_code)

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
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        data = [run.to_dict() for run in self.list_runs()]
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.index_path)

    @staticmethod
    def _slug(name: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "spec"

    @staticmethod
    def _signal_group(pid: int, sig: signal.Signals) -> None:
        try:
            os.killpg(os.getpgid(pid), sig)
        except ProcessLookupError:
            pass
