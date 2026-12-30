"""Running experiments: progress, the run index, and stopping. Commands are faked."""

import asyncio
import errno
import json
import sys
import time
import zipfile
from pathlib import Path

import psutil
import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio import runs
from genesis_forge_studio.files import WorkspaceInUseError, WorkspaceLock
from genesis_forge_studio.runs import Run, RunManager
from genesis_forge_studio.server import create_app
from genesis_forge_studio.workspace import Workspace

# What a train.py and rsl_rl print, colors and all
FAKE_TRAINING = r"""
import time
print("Logging to: logs/walker")
print("Actor Model: MLPModel(")
for i in range(3):
    print(f"\x1b[1m Learning iteration {i}/3 \x1b[0m")
    print(f"                         Iteration time: 1.2{i}s")
    print(f"                                    ETA: 0:00:0{3 - i}")
    time.sleep(0.05)
"""


def test_parse_progress():
    assert RunManager.parse_progress("\x1b[1m Learning iteration 4/155 \x1b[0m") == {
        "iteration": 5,
        "total_iterations": 155,
    }
    assert RunManager.parse_progress("        ETA: 0:12:07") == {"eta": "0:12:07"}
    assert RunManager.parse_progress("     Iteration time: 2.31s") == {
        "iteration_sec": 2.31
    }
    assert RunManager.parse_progress("Mean reward: 3.2") == {}
    # The stages before the first iteration
    assert RunManager.parse_progress("Logging to: logs/go2") == {"stage": "building"}
    assert RunManager.parse_progress("Resolved observation sets:") == {
        "stage": "first_iteration"
    }
    assert RunManager.parse_progress("Actor MLP: Sequential(") == {
        "stage": "first_iteration"
    }


async def wait_until_done(
    manager: RunManager, run_id: str, timeout: float = 30
) -> None:
    deadline = time.monotonic() + timeout
    while manager.get(run_id).status in ("queued", "running"):
        assert time.monotonic() < deadline, "the run didn't finish"
        await asyncio.sleep(0.05)


async def wait_for_line(
    manager: RunManager, run_id: str, line: str, timeout: float = 30
) -> None:
    deadline = time.monotonic() + timeout
    while line not in manager.log(run_id).lines:
        assert time.monotonic() < deadline, f"the run never printed {line!r}"
        await asyncio.sleep(0.05)


def wait_until_gone(pid: int) -> None:
    deadline = time.monotonic() + 5
    while psutil.pid_exists(pid):
        assert time.monotonic() < deadline, f"process {pid} is still running"
        time.sleep(0.05)


def test_a_run_reports_progress_and_output(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        command = run.command
        # The worker hasn't picked it up yet, so its command can still be swapped for a fake
        run.command = [sys.executable, "-c", FAKE_TRAINING]
        await wait_until_done(manager, run.id)
        await manager.shutdown()
        return manager, run, command

    manager, run, command = asyncio.run(scenario())
    assert run.status == "completed"
    assert run.exit_code == 0
    assert (run.iteration, run.total_iterations, run.eta) == (3, 3, "0:00:01")
    assert run.iteration_sec == 1.22
    # Its stages ended with the first iteration
    assert (run.stage, run.stage_at) == (None, None)
    assert Path(run.log_dir) == workspace.root / "walker" / "logs" / f"studio-{run.id}"
    assert command == [
        "uv", "run", "--directory", str(workspace.root / "walker"),
        "python", "train.py",
        "--num_envs", "16",
        "--max_iterations", "3",
        "--device", "cpu",
        "--exp_name", f"studio-{run.id}",
    ]  # fmt: skip

    lines, count = manager.log(run.id).since(0)
    # Colors are stripped, and the studio notes the command and how it ended
    assert lines[0].startswith("[studio] $ ")
    assert "Learning iteration 2/3" in lines[-4]
    assert lines[-1] == "[studio] exited with code 0"
    assert count == len(lines)
    new, _ = manager.log(run.id).since(count - 1)
    assert new == [lines[-1]]


def test_a_locked_project_runs_with_its_locked_versions(workspace: Workspace):
    (workspace.root / "walker" / "uv.lock").write_text("")

    async def scenario():
        return RunManager(workspace).create(
            workspace.experiment("code:walker"), 16, 3, "cpu"
        )

    assert asyncio.run(scenario()).command[:3] == ["uv", "run", "--frozen"]


def test_an_unsupported_experiment_cant_be_run(workspace: Workspace):
    (workspace.root / "walker" / "train.py").write_text("print('no arguments')")

    async def scenario():
        RunManager(workspace).create(workspace.experiment("code:walker"), 16, 3, "cpu")

    with pytest.raises(ValueError, match="can't be run"):
        asyncio.run(scenario())


def test_a_run_says_what_stage_it_failed_in(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        stages = []
        # Each stage lasts long enough for the loop below to see it
        run.command = [
            sys.executable, "-c",
            "import time; time.sleep(0.5); print('Logging to: logs', flush=True); "
            "time.sleep(0.5); raise SystemExit(1)",
        ]  # fmt: skip
        while manager.get(run.id).status in ("queued", "running"):
            if run.stage and run.stage not in stages:
                stages.append(run.stage)
            await asyncio.sleep(0.01)
        await manager.shutdown()
        return run, stages

    run, stages = asyncio.run(scenario())
    assert stages == ["loading", "building"]
    assert run.status == "failed"
    assert run.stage == "building"


def test_a_failed_run(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        run.command = [sys.executable, "-c", "raise SystemExit(3)"]
        await wait_until_done(manager, run.id)
        await manager.shutdown()
        return run

    run = asyncio.run(scenario())
    assert (run.status, run.exit_code) == ("failed", 3)


def test_output_that_cant_be_read_stops_the_training(workspace: Workspace):
    pid_file = workspace.root / "pid"

    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        # A line longer than the reader takes, then training that would go on for a minute
        run.command = [
            sys.executable, "-c",
            f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
            "print('x' * 2**21, flush=True); time.sleep(60)",
        ]  # fmt: skip
        await wait_until_done(manager, run.id, timeout=20)
        await manager.shutdown()
        return run

    run = asyncio.run(scenario())
    assert run.status == "failed"
    assert not psutil.pid_exists(int(pid_file.read_text()))


def test_a_run_stopped_while_it_starts_stays_stopped(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
):
    spawned = []
    spawn = asyncio.create_subprocess_exec

    async def scenario():
        manager = RunManager(workspace)

        async def spawn_while_stopping(*args, **kwargs):
            await manager.stop(run.id)
            spawned.append(await spawn(*args, **kwargs))
            return spawned[-1]

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn_while_stopping)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        run.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        while not spawned:
            await asyncio.sleep(0.05)
        # It's killed rather than left to train
        await asyncio.wait_for(spawned[0].wait(), 10)
        await asyncio.sleep(0.1)
        await manager.shutdown()
        return run

    run = asyncio.run(scenario())
    assert run.status == "stopped"


def test_stopping_a_run_and_cancelling_a_queued_one(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        experiment = workspace.experiment("code:walker")
        running = manager.create(experiment, 16, 3, "cpu")
        running.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        queued = manager.create(experiment, 16, 3, "cpu")
        while manager.get(running.id).status != "running":
            await asyncio.sleep(0.05)
        # Only one run goes at a time
        assert manager.get(queued.id).status == "queued"
        await manager.stop(queued.id)
        await manager.stop(running.id)
        await wait_until_done(manager, running.id)
        await manager.shutdown()
        return running, queued

    running, queued = asyncio.run(scenario())
    assert running.status == "stopped"
    assert queued.status == "stopped"


def test_the_index_survives_a_restart(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        done = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        done.command = [sys.executable, "-c", "print('hi')"]
        await wait_until_done(manager, done.id)
        await manager.shutdown()
        return done

    done = asyncio.run(scenario())
    # A run that was going when the studio stopped
    index = json.loads((workspace.state_dir / "runs.json").read_text())
    index.append({**index[0], "id": "lost", "status": "running", "created_at": 0})
    (workspace.state_dir / "runs.json").write_text(json.dumps(index))

    async def reload():
        return RunManager(workspace)

    manager = asyncio.run(reload())
    assert manager.get(done.id).status == "completed"
    assert manager.get("lost").status == "interrupted"
    # Its output is read back from the log file
    lines, _ = manager.log(done.id).since(0)
    assert "hi" in lines


def test_a_broken_index_is_set_aside(workspace: Workspace):
    workspace.state_dir.mkdir(parents=True, exist_ok=True)
    (workspace.state_dir / "runs.json").write_text("[{not json")

    async def reload():
        return RunManager(workspace)

    manager = asyncio.run(reload())
    assert manager.list_runs() == []
    assert (workspace.state_dir / "runs.json.bad").read_text() == "[{not json"
    assert not (workspace.state_dir / "runs.json").exists()


def test_running_an_unknown_experiment_is_not_found(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        response = client.post(
            "/api/runs",
            json={"experiment_id": "code:nowhere", "num_envs": 1, "max_iterations": 1},
        )
    assert response.status_code == 404


def test_spec_runs_log_into_the_workspace(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        return manager.create(workspace.experiment("spec:specs/go2.json"), 16, 3, "cpu")

    run = asyncio.run(scenario())
    assert run.log_dir == str(workspace.state_dir / "runs" / "go2" / run.id)
    assert run.command[1:3] == ["-m", "genesis_forge_studio.train_spec"]


def test_what_a_run_trained_with(tmp_path):
    spec = {
        "schema_version": 1,
        "name": "n",
        "scene": {"robot": {"file": "go2.urdf"}},
        "training": {"cfg": {"seed": 7}},
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "git").mkdir()
    # What rsl_rl's store_code_state writes
    (tmp_path / "git" / "repo.diff").write_text(
        "--- git commit ---\nabc123\n\n\n--- git status ---\nOn branch main\n"
        "Changes not staged for commit:\n\tmodified:   train.py\n\n"
        "Untracked files:\n\tnotes.md\n\n\n--- git diff ---\n+changed\n"
    )
    run = Run(
        id="r",
        experiment_id="e",
        experiment_kind="spec",
        name="n",
        log_dir=str(tmp_path),
        num_envs=1,
        max_iterations=1,
        device="cpu",
    )
    for iteration in (0, 100, 50):
        save_checkpoint(run, iteration)
    # This one was cut off while it was being saved
    (tmp_path / "model_150.pt").write_bytes(b"cut off")

    trained = run.trained_with()

    assert trained["seed"] == 7
    assert trained["spec"]["training"]["cfg"] == {"seed": 7}
    assert trained["git"] == [
        {
            "name": "repo",
            "commit": "abc123",
            "branch": "main",
            "changed": ["train.py", "notes.md"],
        }
    ]
    assert [c["iteration"] for c in trained["checkpoints"]] == [0, 50, 100]


def test_a_queued_run_trains_the_spec_as_it_was(workspace: Workspace):
    spec_file = workspace.root / "specs" / "go2.json"
    queued = spec_file.read_text()

    async def scenario():
        experiment = workspace.experiment("spec:specs/go2.json")
        return RunManager(workspace).create(experiment, 16, 3, "cpu")

    run = asyncio.run(scenario())
    spec_file.write_text(queued.replace("go2.urdf", "another.urdf"))

    trained_file = Path(run.command[3])
    assert trained_file.read_text() == queued


def test_what_training_leaves_running_doesnt_hold_up_the_queue(workspace: Workspace):
    pid_file = workspace.root / "pid"
    # Training that exits, but starts something that goes on and shares its output
    leaves_a_helper = (
        "import subprocess, sys; "
        "helper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(helper.pid))"
    )

    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        run.command = [sys.executable, "-c", leaves_a_helper]
        await wait_until_done(manager, run.id, timeout=20)
        await manager.shutdown()
        return run

    run = asyncio.run(scenario())
    assert (run.status, run.exit_code) == ("completed", 0)
    wait_until_gone(int(pid_file.read_text()))


def test_stopping_a_run_stops_what_it_started(workspace: Workspace):
    pid_file = workspace.root / "pid"
    # Like uv, which starts the Python that trains
    starts_a_helper = (
        "import subprocess, sys, time; "
        "helper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(helper.pid)); "
        "print('Logging to: logs', flush=True); time.sleep(60)"
    )

    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        run.command = [sys.executable, "-c", starts_a_helper]
        while run.stage != "building":
            assert run.status in ("queued", "running")
            await asyncio.sleep(0.05)
        assert psutil.pid_exists(int(pid_file.read_text()))
        await manager.stop(run.id)
        await wait_until_done(manager, run.id)
        await manager.shutdown()
        return run

    assert asyncio.run(scenario()).status == "stopped"
    wait_until_gone(int(pid_file.read_text()))


def test_a_full_disk_doesnt_stop_the_queue(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
):
    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        monkeypatch.setattr(runs, "write_text", disk_full)
        monkeypatch.setattr(
            manager, "console_log_dir", workspace.root / "missing" / "logs"
        )
        experiment = workspace.experiment("code:walker")
        first = manager.create(experiment, 16, 3, "cpu")
        first.command = ["no-such-program"]
        second = manager.create(experiment, 16, 3, "cpu")
        second.command = [sys.executable, "-c", "print('hi')"]
        await wait_until_done(manager, first.id)
        await wait_until_done(manager, second.id)
        await manager.shutdown()
        return first, second

    first, second = asyncio.run(scenario())
    assert first.status == "failed"
    assert second.status == "completed"


def test_closing_the_studio_starts_no_other_run(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        experiment = workspace.experiment("code:walker")
        running = manager.create(experiment, 16, 3, "cpu")
        running.command = [sys.executable, "-c", "import time; time.sleep(60)"]
        queued = manager.create(experiment, 16, 3, "cpu")
        while running.status != "running":
            await asyncio.sleep(0.05)
        await manager.shutdown()
        return running, queued

    running, queued = asyncio.run(scenario())
    assert running.status == "stopped"
    assert (queued.status, queued.started_at) == ("queued", None)


def test_a_workspace_opens_in_one_studio_at_a_time(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost"):
        with pytest.raises(WorkspaceInUseError):
            WorkspaceLock(workspace.state_dir).acquire()
    # It's free again once that studio has closed
    lock = WorkspaceLock(workspace.state_dir)
    lock.acquire()
    lock.release()


def save_checkpoint(run: Run, iteration: int) -> None:
    with zipfile.ZipFile(Path(run.log_dir) / f"model_{iteration}.pt", "w") as file:
        file.writestr("data.pkl", b"")


def test_a_stopped_run_goes_on_from_its_latest_checkpoint(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(
            workspace.experiment("spec:specs/go2.json"), 16, 350, "cpu"
        )
        first_command = run.command
        run.command = [
            sys.executable,
            "-c",
            "print('before', flush=True); import time; time.sleep(60)",
        ]
        await wait_for_line(manager, run.id, "before")
        await manager.stop(run.id)
        await wait_until_done(manager, run.id)
        started_at = run.started_at
        save_checkpoint(run, 0)
        save_checkpoint(run, 100)
        # This one was being saved when training ended
        (Path(run.log_dir) / "model_200.pt").write_bytes(b"cut off")

        manager.resume(run)
        queued = run.to_dict()
        command = run.command
        run.command = [
            sys.executable, "-c",
            "print('Logging to: x'); print('Learning iteration 101/350')",
        ]  # fmt: skip
        await wait_until_done(manager, run.id)
        await manager.shutdown()
        return manager, run, first_command, command, queued, started_at

    manager, run, first_command, command, queued, started_at = asyncio.run(scenario())
    checkpoint = str(Path(run.log_dir).resolve() / "model_100.pt")
    assert command[-2:] == ["--resume", checkpoint]
    assert command[1:3] == first_command[1:3]
    assert command[-8:-2] == first_command[-6:]
    assert (queued["status"], queued["iteration"]) == ("queued", 101)
    assert (run.status, run.iteration, run.total_iterations) == ("completed", 102, 350)
    # It's the same run, so it keeps its start and its output
    assert run.started_at == started_at
    assert run.idle_sec > 0
    lines, _ = manager.log(run.id).since(0)
    assert "before" in lines


def test_a_run_resumed_after_a_restart_keeps_its_output(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        run = manager.create(
            workspace.experiment("spec:specs/go2.json"), 16, 350, "cpu"
        )
        manager.log(run.id).append("before")
        save_checkpoint(run, 100)

        # The run was in the index as queued, so the next studio marks it interrupted
        reopened = RunManager(workspace)
        resumed = reopened.resume(reopened.get(run.id))
        reopened.log(run.id).append("after")
        ended_at = resumed.ended_at
        await reopened.stop(run.id)
        return reopened, resumed, ended_at

    manager, run, ended_at = asyncio.run(scenario())
    assert manager.log(run.id).since(0) == (["before", "after"], 2)
    # Cancelling it in the queue doesn't change when it last trained
    assert ended_at is not None
    assert (run.status, run.ended_at) == ("stopped", ended_at)


def test_runs_that_cant_be_resumed(workspace: Workspace, tmp_path: Path):
    async def scenario():
        manager = RunManager(workspace)
        code = manager.create(workspace.experiment("code:walker"), 16, 3, "cpu")
        run = manager.create(
            workspace.experiment("spec:specs/go2.json"), 16, 101, "cpu"
        )
        with pytest.raises(ValueError, match="queued"):
            manager.resume(run)
        for each in (code, run):
            await manager.stop(each.id)
        with pytest.raises(ValueError, match="built in the studio"):
            manager.resume(code)
        with pytest.raises(ValueError, match="no checkpoint"):
            manager.resume(run)
        save_checkpoint(run, 100)
        with pytest.raises(ValueError, match="last iteration"):
            manager.resume(run)
        # A list of runs from someone else can name any folder
        run.log_dir = str(tmp_path)
        with pytest.raises(PermissionError):
            manager.resume(run)

    asyncio.run(scenario())


SPEC_ID = "spec:specs/go2.json"


def test_a_resumed_run_goes_through_the_stages_again(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        manager.start()
        run = manager.create(workspace.experiment(SPEC_ID), 16, 350, "cpu")
        await manager.stop(run.id)
        save_checkpoint(run, 100)
        manager.resume(run)
        code = (
            "import time; print('Logging to: x', flush=True); time.sleep(1); "
            "print('Learning iteration 101/350')"
        )
        run.command = [sys.executable, "-c", code]
        await wait_for_line(manager, run.id, "Logging to: x")
        during = (run.stage, run.iteration)
        await wait_until_done(manager, run.id)
        await manager.shutdown()
        return run, during

    run, during = asyncio.run(scenario())
    assert during == ("building", 101)
    assert (run.stage, run.iteration) == (None, 102)


def test_a_resumed_run_waits_behind_the_ones_already_queued(workspace: Workspace):
    async def scenario():
        manager = RunManager(workspace)
        first, second = (
            manager.create(workspace.experiment(SPEC_ID), 16, 350, "cpu")
            for _ in range(2)
        )
        await manager.stop(first.id)
        save_checkpoint(first, 100)
        manager.resume(first)
        for run in (first, second):
            run.command = [sys.executable, "-c", ""]
        manager.start()
        for run in (first, second):
            await wait_until_done(manager, run.id)
        await manager.shutdown()
        return first, second

    first, second = asyncio.run(scenario())
    assert second.started_at < first.started_at


def test_a_failed_resume_is_reported_with_its_own_error(workspace: Workspace):
    ended = []

    class FakeAlerts:
        def run_started(self):
            pass

        def run_ended(self, run, output):
            ended.append(list(output))

    async def scenario():
        manager = RunManager(workspace, FakeAlerts())
        manager.start()
        run = manager.create(workspace.experiment(SPEC_ID), 16, 350, "cpu")
        run.command = [sys.executable, "-c", "raise ValueError('the first error')"]
        await wait_until_done(manager, run.id)
        save_checkpoint(run, 100)
        manager.resume(run)
        run.command = [sys.executable, "-c", "raise SystemExit('the second error')"]
        await wait_until_done(manager, run.id)
        await manager.shutdown()

    asyncio.run(scenario())
    first, second = ended
    assert "ValueError: the first error" in first
    assert "ValueError: the first error" not in second
    assert "the second error" in second


@pytest.mark.parametrize("saved_as", ["relative", "absolute"])
def test_a_run_still_works_when_the_workspace_is_moved(tmp_path: Path, saved_as: str):
    """Runs used to be saved with their whole path, so those have to be found too."""
    before = tmp_path / "before"
    log_dir = before / ".studio" / "runs" / "go2" / "a-run"
    log_dir.mkdir(parents=True)
    run = Run(
        id="a-run", experiment_id=SPEC_ID, experiment_kind="spec", name="go2",
        log_dir=str(log_dir), num_envs=1, max_iterations=350, device="cpu",
        status="stopped",
    )  # fmt: skip
    save_checkpoint(run, 100)
    index = before / ".studio" / "runs.json"
    index.write_text(json.dumps([run.to_dict()]))
    if saved_as == "relative":
        RunManager(Workspace(before))._save()
        assert json.loads(index.read_text())[0]["log_dir"] == ".studio/runs/go2/a-run"

    after = before.rename(tmp_path / "after")
    manager = RunManager(Workspace(after))
    moved = manager.get("a-run")
    assert Path(moved.log_dir) == after.resolve() / ".studio/runs/go2/a-run"
    assert manager.resume(moved).status == "queued"
