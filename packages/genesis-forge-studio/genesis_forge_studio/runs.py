"""Launching training runs, one at a time, and keeping track of them."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import sys
import time
import zipfile
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypedDict

from genesis_forge.spec import SpecError

from .alerts import STUDIO_ERROR_LINE, STUDIO_LINE, Alerts
from .files import move_to_trash, write_text
from .processes import ProcessTree, python_env
from .workspace import Experiment, ExperimentKind, Workspace, complete_spec

logger = logging.getLogger(__name__)

RunStatus = Literal[
    "queued", "running", "completed", "failed", "stopped", "interrupted"
]
ACTIVE_STATUSES = ("queued", "running")
# How a run ends when it has more to train
UNFINISHED_STATUSES = ("failed", "stopped", "interrupted")

# What a run trains on
Device = Literal["gpu", "cpu"]

# What a running run is doing before its first iteration, which can take minutes
RunStage = Literal["loading", "building", "first_iteration"]

# How many lines of output each run keeps in memory; the whole log is also written to a file
LOG_BUFFER_LINES = 5000
# How many of them a reader gets at a time, unless it asks for another number
DEFAULT_LOG_LINES = 500
# The longest line of output the studio can read. Reading fails on a longer one.
MAX_LINE_BYTES = 2**20

# How long a stopped run gets to exit before it's killed
STOP_TIMEOUT_SEC = 10
# How often to check whether the training process has exited
EXIT_CHECK_SEC = 0.1
# How long to keep reading output after training exits, before stopping what it left running
LAST_OUTPUT_SEC = 2
# How long the studio waits, when it closes, for a stopped run's result to be recorded
SHUTDOWN_RECORD_SEC = LAST_OUTPUT_SEC + 1

# What the studio logs before the command that starts a run's training
COMMAND_LINE = f"{STUDIO_LINE}$ "

# The codes that color text in a terminal
ANSI_CODE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# rsl_rl prints this at the top of every iteration's summary, counting from 0
ITERATION_LINE = re.compile(r"Learning iteration (\d+)/(\d+)")
ETA_LINE = re.compile(r"ETA:\s*([0-9:.]+)")
ITERATION_TIME_LINE = re.compile(r"Iteration time:\s*([0-9.]+)s")
# rsl_rl's checkpoints, by the iteration they were saved at
CHECKPOINT_FILE = re.compile(r"model_(\d+)\.pt")
# The lines that start each stage. The examples' train.py and the studio's both print where
# they log to before building the environment, and rsl_rl describes its models once it's built.
# rsl_rl before 3.0 prints "Actor MLP".
STAGE_LINES: dict[RunStage, re.Pattern] = {
    "building": re.compile(r"^Logging to:"),
    "first_iteration": re.compile(r"Resolved observation sets|Actor Model|Actor MLP"),
}
# One section of the file rsl_rl writes about a git repository: a "--- git status ---" heading,
# then the text up to the next heading or the end
GIT_SECTION = re.compile(
    r"^--- git (\w+) ---\n(.*?)(?=^--- git \w+ ---$|\Z)", re.MULTILINE | re.DOTALL
)
GIT_BRANCH = re.compile(r"^On branch (.+)$", re.MULTILINE)


class Progress(TypedDict, total=False):
    """What one line of output says about a run. Lines that say nothing give an empty one."""

    iteration: int
    total_iterations: int
    iteration_sec: float
    eta: str
    stage: RunStage


@dataclass
class Run:
    """One training run of an experiment, and how far it has got."""

    id: str
    experiment_id: str
    experiment_kind: ExperimentKind
    name: str
    #: The folder training writes its metrics, videos and checkpoints to
    log_dir: str
    num_envs: int
    max_iterations: int
    device: Device
    status: RunStatus = "queued"
    command: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    ended_at: float | None = None
    #: How long the run wasn't training between its start and end, if it was resumed
    idle_sec: float = 0
    exit_code: int | None = None
    iteration: int = 0
    total_iterations: int | None = None
    #: How long the latest iteration took
    iteration_sec: float | None = None
    eta: str | None = None
    #: What the run is doing before its first iteration, and None after that
    stage: RunStage | None = None
    #: When the stage started, so the page can show how long it has taken
    stage_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def last_checkpoint(self) -> dict | None:
        """The latest checkpoint that was saved in full, or None if there isn't one."""
        checkpoints = self._checkpoints(Path(self.log_dir))
        return checkpoints[-1] if checkpoints else None

    def trained_with(self) -> dict:
        """
        What the run trained with, from its log directory: the spec it copied there, its seed,
        the state of each git repository rsl_rl recorded, and its checkpoints.
        """
        log_dir = Path(self.log_dir)
        spec_file = log_dir / "spec.json"
        spec = None
        seed = None
        has_spec = spec_file.is_file()
        if has_spec:
            spec = json.loads(spec_file.read_text(encoding="utf-8"))
            try:
                spec = complete_spec(spec)
                seed = spec["training"]["cfg"].get("seed")
            except SpecError:
                # The spec is from another version of Genesis Forge. Show it as it was saved.
                pass
        return {
            "log_dir": str(log_dir),
            "spec": spec,
            "seed": seed,
            "git": self._repositories(log_dir),
            "checkpoints": self._checkpoints(log_dir),
        }

    @staticmethod
    def _repositories(log_dir: Path) -> list[dict]:
        """
        The state each git repository was in when the run started. rsl_rl writes one file for
        each, with its commit, ``git status`` and ``git diff``.
        """
        repositories = []
        for diff in sorted((log_dir / "git").glob("*.diff")):
            sections = dict(
                GIT_SECTION.findall(diff.read_text(encoding="utf-8", errors="replace"))
            )
            status = sections.get("status", "")
            branch = GIT_BRANCH.search(status)
            # git status indents each file with a tab, like "\tmodified:   train.py"
            file_lines = [line for line in status.splitlines() if line.startswith("\t")]
            repositories.append(
                {
                    "name": diff.stem,
                    "commit": sections.get("commit", "").strip() or None,
                    "branch": branch.group(1) if branch else None,
                    # With changed or new files, the commit alone doesn't reproduce the run
                    "changed": [line.split(":", 1)[-1].strip() for line in file_lines],
                }
            )
        return repositories

    @staticmethod
    def _checkpoints(log_dir: Path) -> list[dict]:
        """The checkpoints that were saved in full, the latest last."""
        checkpoints = []
        for path in log_dir.glob("model_*.pt"):
            match = CHECKPOINT_FILE.fullmatch(path.name)
            # torch saves a zip file. One that was cut off, like by a full disk, isn't valid.
            is_complete = zipfile.is_zipfile(path)
            if match and is_complete:
                checkpoints.append(
                    {"iteration": int(match.group(1)), "file": path.name}
                )
        return sorted(
            checkpoints,
            key=lambda checkpoint: (checkpoint["iteration"], checkpoint["file"]),
        )

    @classmethod
    def from_dict(cls, data: dict) -> Run:
        """A run from the saved index. Fields this version doesn't have are left out."""
        fields = cls.__dataclass_fields__
        return cls(**{key: value for key, value in data.items() if key in fields})


class RunLog:
    """A run's output: the latest lines in memory, numbered so a reader can ask for what's new."""

    def __init__(self, path: Path):
        self.path = path
        self.lines: deque[str] = deque(maxlen=LOG_BUFFER_LINES)
        #: How many lines the run has printed, with the ones no longer in memory
        self.count = 0

    def append(self, line: str) -> None:
        self.lines.append(line)
        self.count += 1
        try:
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        except OSError as error:
            # The disk may be full. The line is still in memory, and training can go on.
            logger.warning("Couldn't write to %s: %s", self.path, error)

    def since(
        self, after: int, limit: int = DEFAULT_LOG_LINES
    ) -> tuple[list[str], int]:
        """
        The lines printed since a reader last asked.

        Args:
            after: How many lines the reader has been given already.
            limit: The most lines to return. When there are more, the latest ones are returned.

        Returns:
            The lines, and the count to pass as ``after`` next time.
        """
        is_on_disk_only = not self.lines and self.path.exists()
        if is_on_disk_only:
            # The run is from before the studio restarted
            with self.path.open(encoding="utf-8", errors="replace") as file:
                for line in file:
                    self.lines.append(line.rstrip("\n"))
                    self.count += 1
        new_count = min(self.count - after, len(self.lines))
        if new_count <= 0:
            return [], self.count
        returned_count = min(new_count, limit)
        return list(self.lines)[-returned_count:], self.count


class RunManager:
    """
    Runs experiments one at a time, since they share one GPU, and queues the rest.

    The run index is saved in ``<workspace>/.studio/runs.json``, so runs are listed again after
    the studio restarts. A run that was going when the studio stopped is marked ``interrupted``.

    Args:
        workspace: The workspace whose experiments are run.
        alerts: Told when a run starts and ends.
    """

    def __init__(self, workspace: Workspace, alerts: Alerts | None = None):
        self.workspace = workspace
        self.alerts = alerts
        self.index_path = workspace.state_dir / "runs.json"
        #: Where each run's printed output is kept
        self.console_log_dir = workspace.state_dir / "logs"
        self.runs: dict[str, Run] = {}
        self.logs: dict[str, RunLog] = {}
        #: The ids of the runs waiting to train, the next one first
        self._queue: list[str] = []
        #: Wakes the worker when a run is added to the queue
        self._has_queued = asyncio.Event()
        #: The run that's training
        self._training: ProcessTree | None = None
        self._running_id: str | None = None
        #: The ids of the runs being stopped, which end as "stopped" rather than "failed"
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
            deadline = time.monotonic() + SHUTDOWN_RECORD_SEC
            while self._running_id is not None:
                is_out_of_time = time.monotonic() >= deadline
                if is_out_of_time:
                    break
                await asyncio.sleep(EXIT_CHECK_SEC)
        if self._worker is not None:
            self._worker.cancel()

    """
    Runs
    """

    def list_runs(self, experiment_id: str | None = None) -> list[Run]:
        """The runs of one experiment, or of all of them, newest first."""
        runs = [
            run
            for run in self.runs.values()
            if experiment_id is None or run.experiment_id == experiment_id
        ]
        return sorted(runs, key=lambda run: run.created_at, reverse=True)

    def get(self, run_id: str) -> Run:
        return self.runs[run_id]

    def log(self, run_id: str) -> RunLog:
        if run_id not in self.logs:
            self.logs[run_id] = RunLog(self.console_log_dir / f"{run_id}.log")
        return self.logs[run_id]

    def create(
        self, experiment: Experiment, num_envs: int, max_iterations: int, device: Device
    ) -> Run:
        """
        Put a new run in the queue.

        Raises:
            ValueError: If the experiment can't be run, or it needs uv and uv isn't installed.
        """
        if experiment.unsupported:
            raise ValueError(
                f"{experiment.name} can't be run: {experiment.unsupported}"
            )
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        options = self._training_options(num_envs, max_iterations, device)
        if experiment.kind == "code":
            log_dir, command = self._code_command(experiment, run_id, options)
        else:
            log_dir, command = self._spec_command(experiment, run_id, options)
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
        self._enqueue(run_id)
        return run

    def resume(self, run: Run) -> Run:
        """
        Put a spec's run that didn't finish back in the queue, to go on from its latest
        checkpoint. It trains the copy of the spec it started with, up to the same number of
        iterations. The spec's Python modules and robot files aren't copied, so it uses those as
        they are now.

        Raises:
            ValueError: If the run can't go on.
            PermissionError: If the run's folder isn't one that the studio made for it.
        """
        if run.experiment_kind != "spec":
            raise ValueError("Only experiments built in the studio can be resumed")
        if run.status not in UNFINISHED_STATUSES:
            raise ValueError(f"This run is {run.status}, so there's nothing to resume")
        log_dir = self._own_log_dir(run)
        checkpoint = run.last_checkpoint()
        if checkpoint is None:
            raise ValueError("This run has no checkpoint to go on from")
        iterations_done = checkpoint["iteration"] + 1
        if iterations_done >= run.max_iterations:
            raise ValueError("This run's latest checkpoint is from its last iteration")

        # The index can come from someone else, so make the command again rather than run its own
        options = self._training_options(run.num_envs, run.max_iterations, run.device)
        run.command = [
            *self._train_spec_command(log_dir, options),
            "--resume", str(log_dir / checkpoint["file"]),
        ]  # fmt: skip

        log = self.log(run.id)
        # Read the output so far back into memory, so the new lines are added to it
        log.since(0)
        has_output = log.path.exists()
        if run.ended_at is None and has_output:
            # The studio closed before it could record the end. Its last output was about then.
            run.ended_at = log.path.stat().st_mtime

        run.status = "queued"
        run.iteration = iterations_done
        run.exit_code = None
        run.eta = None
        self._save()
        self._enqueue(run.id)
        return run

    def _enqueue(self, run_id: str) -> None:
        self._queue.append(run_id)
        self._has_queued.set()

    @staticmethod
    def _training_options(
        num_envs: int, max_iterations: int, device: Device
    ) -> list[str]:
        """The options that both a code experiment's train.py and the studio's take."""
        return [
            "--num_envs", str(num_envs),
            "--max_iterations", str(max_iterations),
            "--device", device,
        ]  # fmt: skip

    @staticmethod
    def _code_command(
        experiment: Experiment, run_id: str, options: list[str]
    ) -> tuple[Path, list[str]]:
        """The folder a code experiment's run logs to, and the command that trains it."""
        uv = shutil.which("uv")
        if uv is None:
            raise ValueError(
                "Training a code experiment needs uv, which runs it with its own "
                "packages. Install it from https://docs.astral.sh/uv/"
            )
        # train.py clears logs/<exp_name> when it starts, so every run gets its own name
        exp_name = f"studio-{run_id}"
        # An exported project has no lock file until it's first synced
        has_lock_file = (experiment.path / "uv.lock").exists()
        frozen = ["--frozen"] if has_lock_file else []
        command = [
            "uv", "run", *frozen, "--directory", str(experiment.path),
            "python", "train.py", *options,
            "--exp_name", exp_name,
        ]  # fmt: skip
        return experiment.path / "logs" / exp_name, command

    def _spec_command(
        self, experiment: Experiment, run_id: str, options: list[str]
    ) -> tuple[Path, list[str]]:
        """
        The folder a spec's run logs to, and the command that trains it. The run trains a copy of
        the spec, so editing the spec while the run is queued doesn't change what it trains.
        """
        runs_dir = self.workspace.state_dir / "runs"
        log_dir = runs_dir / self.slug(experiment.name) / run_id
        log_dir.mkdir(parents=True)
        shutil.copyfile(experiment.path, log_dir / "spec.json")
        return log_dir, self._train_spec_command(log_dir, options)

    @staticmethod
    def _train_spec_command(log_dir: Path, options: list[str]) -> list[str]:
        """The command that trains the copy of a spec in a run's folder."""
        return [
            sys.executable, "-m", "genesis_forge_studio.train_spec",
            str(log_dir / "spec.json"),
            "--log_dir", str(log_dir), *options,
        ]  # fmt: skip

    def _own_log_dir(self, run: Run) -> Path:
        """
        The folder the studio made for a spec's run. The index can come from someone else, and
        could name any folder on the computer.

        Raises:
            PermissionError: If the run's folder is another one, or a link puts it outside the
                workspace.
        """
        log_dir = Path(run.log_dir).resolve()
        runs_dir = (self.workspace.state_dir / "runs").resolve()
        is_in_workspace = runs_dir.is_relative_to(self.workspace.root)
        if not is_in_workspace:
            raise PermissionError(
                ".studio/runs is a link to a folder outside the workspace"
            )
        is_own_folder = log_dir.parent.parent == runs_dir and log_dir.name == run.id
        if not is_own_folder:
            raise PermissionError(f"{log_dir} isn't a folder the studio made for a run")
        return log_dir

    async def stop(self, run_id: str) -> Run:
        """Stop a run, or take it out of the queue. A run that has ended is left as it is."""
        run = self.runs[run_id]
        if run.status == "queued":
            # It's out of the queue already if the worker is just starting it
            if run_id in self._queue:
                self._queue.remove(run_id)
            self._finish(run, "stopped", None)
        elif run.status == "running" and self._running_id == run_id and self._training:
            self._stopping.add(run_id)
            training = self._training
            training.stop()
            try:
                await asyncio.wait_for(
                    self._wait_for_exit(training.process), STOP_TIMEOUT_SEC
                )
            except asyncio.TimeoutError:
                training.kill()
        return run

    async def delete(self, run: Run) -> None:
        """
        Move everything a spec's run saved to the computer's trash, and take it off the list. The
        run must have ended.

        Raises:
            PermissionError: If the run's folder isn't one that the studio made for it.
            OSError: If its files can't be moved.
        """
        await asyncio.to_thread(move_to_trash, self._own_log_dir(run))
        await asyncio.to_thread(move_to_trash, self.console_log_dir / f"{run.id}.log")
        self.logs.pop(run.id, None)
        self.runs.pop(run.id, None)
        self._save()

    """
    Running
    """

    async def _work(self) -> None:
        """Train the queued runs, one after another, until the studio closes."""
        while not self._closing:
            await self._has_queued.wait()
            if not self._queue:
                self._has_queued.clear()
                continue
            run_id = self._queue.pop(0)
            run = self.runs.get(run_id)
            if run is None or run.status != "queued":
                continue
            try:
                await self._execute(run)
            except Exception as error:
                # Whatever goes wrong in one run, the queue goes on to the next
                logger.exception("Run %s failed in the studio", run.id)
                self.log(run.id).append(
                    f"{STUDIO_ERROR_LINE}{type(error).__name__}: {error}"
                )
                self._finish(run, "failed", None)

    def _environment(self, experiment: Experiment) -> dict[str, str]:
        """The environment variables an experiment is trained with."""
        env = python_env()
        if experiment.kind == "code":
            # This points at the studio's own venv. A code experiment uses the one in its folder.
            env.pop("VIRTUAL_ENV", None)
        repo_root = self.workspace.repo_root
        if repo_root is not None:
            # Each example's venv holds its own copy of genesis-forge. Put this checkout's
            # packages first, so the example trains with the code in the checkout.
            python_path = [
                str(repo_root / "packages" / "genesis-forge"),
                str(repo_root / "packages" / "genesis-forge-runtime"),
                env.get("PYTHONPATH", ""),
            ]
            env["PYTHONPATH"] = os.pathsep.join(python_path)
        return env

    async def _execute(self, run: Run) -> None:
        """Train one run, from starting its process to recording how it ended."""
        experiment = self.workspace.experiment(run.experiment_id)
        log = self.log(run.id)
        cwd = experiment.path if experiment.kind == "code" else experiment.path.parent

        log.append(f"{COMMAND_LINE}{' '.join(run.command)}")
        training = await ProcessTree.start(
            *run.command,
            cwd=cwd,
            env=self._environment(experiment),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            limit=MAX_LINE_BYTES,
        )
        if run.status != "queued":
            # The run was stopped while its process was starting, and is already marked stopped
            training.kill()
            await training.process.wait()
            return
        self._training = training
        self._running_id = run.id
        run.status = "running"
        run.stage_at = time.time()
        if run.started_at is None:
            run.started_at = run.stage_at
        elif run.ended_at is not None:
            run.idle_sec += run.stage_at - run.ended_at
        run.ended_at = None
        run.stage = "loading"
        self._save()
        if self.alerts is not None:
            self.alerts.run_started()

        exit_code = await self._follow(run, training)
        if run.id in self._stopping:
            status: RunStatus = "stopped"
        else:
            status = "completed" if exit_code == 0 else "failed"
        log.append(f"{STUDIO_LINE}exited with code {exit_code}")
        self._finish(run, status, exit_code)

    async def _follow(self, run: Run, training: ProcessTree) -> int:
        """
        Read a run's output until its training exits, and return the exit code. Nothing that the
        training started is left running afterwards.
        """
        reading = asyncio.create_task(self._read_output(run, training.process))
        exiting = asyncio.create_task(self._wait_for_exit(training.process))
        try:
            await asyncio.wait({reading, exiting}, return_when=asyncio.FIRST_COMPLETED)
            has_read_all = reading.done()
            if has_read_all:
                # This raises the error that stopped the reading, if there was one
                reading.result()
            exit_code = await exiting
            # Something training started, like TensorBoard, can still be running and holding the
            # output open. Read what's left for a moment, then stop it, so the next run can start.
            await asyncio.wait({reading}, timeout=LAST_OUTPUT_SEC)
            return exit_code
        finally:
            # This also runs when the output can't be read, like when a line is over the limit.
            # The run is then marked failed, so its training must not go on.
            training.kill()
            reading.cancel()
            exiting.cancel()

    async def _read_output(self, run: Run, process: asyncio.subprocess.Process) -> None:
        """Log what a run prints, and update its progress from it, until the output ends."""
        assert process.stdout is not None
        log = self.log(run.id)
        while True:
            line = await process.stdout.readline()
            if not line:
                return
            text = ANSI_CODE.sub("", line.decode(errors="replace").rstrip())
            log.append(text)
            self._record_progress(run, self.parse_progress(text))

    @staticmethod
    def parse_progress(line: str) -> Progress:
        """
        The progress a line of training output reports, if any: the iteration, its total, how
        long it took, the ETA, or the stage it's reached before the first iteration.
        """
        line = ANSI_CODE.sub("", line)
        iteration = ITERATION_LINE.search(line)
        if iteration:
            return {
                "iteration": int(iteration.group(1)) + 1,
                "total_iterations": int(iteration.group(2)),
            }
        iteration_time = ITERATION_TIME_LINE.search(line)
        if iteration_time:
            return {"iteration_sec": float(iteration_time.group(1))}
        eta = ETA_LINE.search(line)
        if eta:
            return {"eta": eta.group(1)}
        for stage, pattern in STAGE_LINES.items():
            starts_stage = pattern.search(line)
            if starts_stage:
                return {"stage": stage}
        return {}

    def _record_progress(self, run: Run, progress: Progress) -> None:
        """Update a run with what a line of its output said."""
        if "eta" in progress:
            run.eta = progress["eta"]
        elif "iteration_sec" in progress:
            run.iteration_sec = progress["iteration_sec"]
        elif "iteration" in progress:
            run.iteration = progress["iteration"]
            run.total_iterations = progress["total_iterations"]
            # The stages are over once training iterates
            run.stage = None
            run.stage_at = None
            self._save()
        # A resumed run has iterations already, but it goes through the stages again
        elif "stage" in progress and run.stage is not None:
            run.stage = progress["stage"]
            run.stage_at = time.time()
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
        """Record how a run ended, and free the studio for the next one."""
        # A resumed run that's cancelled in the queue ended before, when it last trained
        has_ended_before = run.status == "queued" and run.ended_at is not None
        if not has_ended_before:
            run.ended_at = time.time()
        run.status = status
        run.exit_code = exit_code
        if self._running_id == run.id:
            self._running_id = None
            self._training = None
        self._stopping.discard(run.id)
        self._save()
        if self.alerts is not None:
            self.alerts.run_ended(run, self._latest_output(run))

    def _latest_output(self, run: Run) -> list[str]:
        """
        What a run printed since it last started. A resumed run's log also has the output from
        before, with the error that ended it then.
        """
        output, _ = self.log(run.id).since(0)
        for index in range(len(output) - 1, -1, -1):
            is_command = output[index].startswith(COMMAND_LINE)
            if is_command:
                return output[index:]
        return output

    """
    The index
    """

    def _load(self) -> None:
        """Read the runs from the last time the studio was open."""
        has_index = self.index_path.exists()
        if not has_index:
            return
        try:
            saved_runs = json.loads(self.index_path.read_text(encoding="utf-8"))
            runs = [Run.from_dict(saved_run) for saved_run in saved_runs]
        except (ValueError, TypeError, AttributeError) as error:
            # Move a broken index aside, so the studio can start and you can still look at it
            broken_path = self.index_path.with_suffix(".json.bad")
            self.index_path.replace(broken_path)
            logger.warning(
                "Couldn't read %s (%s); it was moved to %s",
                self.index_path,
                error,
                broken_path,
            )
            return
        for run in runs:
            if run.status in ACTIVE_STATUSES:
                run.status = "interrupted"
            # The file can come from someone else. A relative path would mean another folder to
            # an export, which runs in the spec's folder.
            run.log_dir = str(self._find_log_dir(run))
            self.runs[run.id] = run

    def _find_log_dir(self, run: Run) -> Path:
        """The folder of a run in the index, even if the workspace was moved since it was saved."""
        log_dir = self.workspace.root / run.log_dir
        is_there = log_dir.exists()
        if is_there or run.experiment_kind != "spec":
            return log_dir
        # Runs used to be saved with their whole path, which a moved workspace no longer has
        moved = self.workspace.state_dir / "runs" / log_dir.parent.name / log_dir.name
        is_moved = moved.exists()
        return moved if is_moved else log_dir

    def _saved(self, run: Run) -> dict:
        """
        A run as it's saved in the index. A folder in the workspace is saved relative to it, so
        the run still works when the workspace is moved.
        """
        data = run.to_dict()
        log_dir = Path(run.log_dir)
        is_in_workspace = log_dir.is_relative_to(self.workspace.root)
        if is_in_workspace:
            data["log_dir"] = log_dir.relative_to(self.workspace.root).as_posix()
        return data

    def _save(self) -> None:
        data = [self._saved(run) for run in self.list_runs()]
        try:
            self.console_log_dir.mkdir(parents=True, exist_ok=True)
            write_text(self.index_path, json.dumps(data, indent=2))
        except OSError as error:
            # The disk may be full. The runs are still in memory, and the next change tries again.
            logger.warning("Couldn't save the list of runs: %s", error)

    @staticmethod
    def slug(name: str) -> str:
        """An experiment's name as a folder name."""
        return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "spec"
