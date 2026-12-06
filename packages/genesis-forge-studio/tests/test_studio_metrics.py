"""Reading a run's scalars and videos, and the API that serves them."""

import os
from pathlib import Path

from fastapi.testclient import TestClient
from torch.utils.tensorboard import SummaryWriter

from genesis_forge_studio.metrics import (
    ScalarReader,
    group_tags,
    list_videos,
    tag_group,
)
from genesis_forge_studio.server import create_app
from genesis_forge_studio.tensorboard import logdir_spec
from genesis_forge_studio.workspace import Workspace


def write_events(log_dir: Path, steps: range) -> None:
    writer = SummaryWriter(str(log_dir))
    for step in steps:
        writer.add_scalar("Train/mean_reward", step * 0.5, step)
        writer.add_scalar("Rewards / height_target", -step, step)
    writer.close()


def test_tag_groups():
    assert tag_group("Train/mean_reward") == "Train"
    assert tag_group("Rewards / height_target") == "Rewards"
    assert tag_group("lonely") == "Other"
    groups = group_tags(
        [
            "Perf/fps",
            "Zeta/x",
            "Rewards / b",
            "Rewards / a",
            "Train/mean_reward",
            "lonely",
        ]
    )
    assert [g["name"] for g in groups] == ["Train", "Rewards", "Perf", "Other", "Zeta"]
    assert groups[1]["tags"] == ["Rewards / a", "Rewards / b"]


def test_scalar_reader_picks_up_new_events(tmp_path: Path):
    reader = ScalarReader(tmp_path)
    assert reader.tags() == []
    assert reader.scalars() == {}

    write_events(tmp_path, range(3))
    assert sorted(reader.tags()) == ["Rewards / height_target", "Train/mean_reward"]
    assert reader.scalars(["Train/mean_reward"]) == {
        "Train/mean_reward": [[0, 0.0], [1, 0.5], [2, 1.0]]
    }
    assert reader.scalars(["Train/mean_reward"], since_step=1) == {
        "Train/mean_reward": [[2, 1.0]]
    }
    assert reader.scalars(["Missing/tag"]) == {"Missing/tag": []}

    write_events(tmp_path, range(3, 5))
    assert len(reader.scalars(["Train/mean_reward"])["Train/mean_reward"]) == 5


def test_videos_newest_first(tmp_path: Path):
    assert list_videos(tmp_path) == []
    videos = tmp_path / "videos"
    (videos / ".tmp").mkdir(parents=True)
    for name, mtime in [("100.mp4", 300), ("25.mp4", 200), ("50.mp4", 100)]:
        (videos / name).write_bytes(b"x")
        os.utime(videos / name, (mtime, mtime))
    # Still being recorded
    (videos / ".tmp" / "125.mp4").write_bytes(b"x")
    assert [v["name"] for v in list_videos(tmp_path)] == ["100.mp4", "25.mp4", "50.mp4"]


def test_logdir_spec():
    assert logdir_spec({"b": Path("/x/b"), "a": Path("/x/a")}) == "a:/x/a,b:/x/b"


def test_api(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        experiments = client.get("/api/experiments").json()["experiments"]
        assert {e["id"] for e in experiments} == {"code:walker", "spec:specs/go2.json"}

        assert client.get("/api/runs/nope").status_code == 404
        missing = client.post(
            "/api/runs",
            json={"experiment_id": "code:nope", "num_envs": 1, "max_iterations": 1},
        )
        assert missing.status_code == 404
        invalid = client.post(
            "/api/runs",
            json={"experiment_id": "code:walker", "num_envs": 0, "max_iterations": 1},
        )
        assert invalid.status_code == 422


def test_api_unsupported_experiment(workspace: Workspace):
    (workspace.root / "walker" / "train.py").write_text("")
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        response = client.post(
            "/api/runs",
            json={"experiment_id": "code:walker", "num_envs": 1, "max_iterations": 1},
        )
        assert response.status_code == 400
        assert "can't be run" in response.json()["detail"]


def test_api_serves_only_a_runs_own_videos(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        run = client.post(
            "/api/runs",
            json={
                "experiment_id": "spec:specs/go2.json",
                "num_envs": 1,
                "max_iterations": 1,
                "device": "cpu",
            },
        ).json()
        client.post(f"/api/runs/{run['id']}/stop")
        videos = Path(run["log_dir"]) / "videos"
        videos.mkdir(parents=True, exist_ok=True)
        (videos / "1.mp4").write_bytes(b"video")
        (Path(run["log_dir"]) / "secret.mp4").write_bytes(b"top secret bytes")

        assert client.get(f"/api/runs/{run['id']}/videos/1.mp4").content == b"video"
        # However the path is written, nothing outside videos/ comes back
        for name in ("..%2Fsecret.mp4", "%2E%2E%2Fsecret.mp4", "secret.mp4"):
            assert (
                b"top secret bytes"
                not in client.get(f"/api/runs/{run['id']}/videos/{name}").content
            )
        assert [
            v["name"] for v in client.get(f"/api/runs/{run['id']}/videos").json()
        ] == ["1.mp4"]
