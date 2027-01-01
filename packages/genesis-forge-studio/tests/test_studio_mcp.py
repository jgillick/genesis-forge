"""The MCP server: the tools an AI assistant works on experiments with, and who can reach them."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.client import Client
from test_studio_metrics import write_events

from genesis_forge_studio.mcp_server import create_mcp_server
from genesis_forge_studio.preview import PreviewError
from genesis_forge_studio.server import create_app
from genesis_forge_studio.settings import Settings
from genesis_forge_studio.studio import Studio
from genesis_forge_studio.workspace import Workspace

SPEC_ID = "spec:specs/go2.json"

MY_REWARDS = '''
from dataclasses import dataclass

import torch

from genesis_forge.managers.config.mdp_fn import MdpFn


@dataclass(kw_only=True, eq=False)
class stay_upright(MdpFn):
    """
    Reward for keeping the base level.

    Tags: posture
    """

    limit: float = 0.3

    def __call__(self, env) -> torch.Tensor:
        return torch.zeros(env.num_envs)
'''


@pytest.fixture
def studio(workspace: Workspace) -> Studio:
    return Studio(workspace, Settings())


@pytest.fixture
def call(studio: Studio):
    """Call a tool, the way an assistant would, and return its result."""
    server = create_mcp_server(studio)

    def call(tool: str, **args):
        async def scenario():
            async with Client(server) as client:
                return await client.call_tool(tool, args)

        return asyncio.run(scenario())

    return call


def result(response) -> object:
    assert not response.is_error, response.content[0].text
    # A dict comes back as one JSON text; a list as one for each of its items
    items = [json.loads(content.text) for content in response.content]
    data = response.structured_content
    if data is not None and set(data) == {"result"}:
        return data["result"]
    return items[0] if len(items) == 1 and isinstance(items[0], dict) else items


def error(response) -> str:
    assert response.is_error
    return response.content[0].text


def test_the_tools_are_listed(studio: Studio):
    async def scenario():
        async with Client(create_mcp_server(studio)) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    names = asyncio.run(scenario())
    assert {"read_spec", "save_spec", "search_catalog", "start_run"} <= set(names)


def test_reading_and_saving_a_spec(call, workspace: Workspace):
    read = result(call("read_spec", experiment=SPEC_ID))
    spec = {**read["spec"], "name": "renamed"}
    save = {"experiment": SPEC_ID, "revision": read["revision"]}
    saved = result(call("save_spec", spec=spec, **save))
    assert "errors" in saved
    file = workspace.root / "specs" / "go2.json"
    assert json.loads(file.read_text())["name"] == "renamed"

    # The file has changed since read_spec, so another save from that version is refused
    message = error(call("save_spec", spec={**spec, "name": "older"}, **save))
    assert "was changed since you opened it" in message
    assert json.loads(file.read_text())["name"] == "renamed"
    # The revision the save returned is the one to go on from
    save["revision"] = saved["revision"]
    assert "errors" in result(call("save_spec", spec=spec, **save))


def test_a_spec_that_cant_be_read_isnt_saved(call, workspace: Workspace):
    before = (workspace.root / "specs" / "go2.json").read_text()
    unreadable = {"scene": 1}
    message = error(
        call("save_spec", experiment=SPEC_ID, spec=unreadable, revision="any")
    )
    assert "schema_version" in message
    assert (workspace.root / "specs" / "go2.json").read_text() == before


def test_the_studios_errors_reach_the_assistant(call):
    assert "no experiment 'spec:nope.json'" in error(
        call("read_spec", experiment="spec:nope.json")
    )
    assert "is a code project" in error(call("read_spec", experiment="code:walker"))


def test_genesiss_error_reaches_the_assistant(
    call, studio: Studio, monkeypatch: pytest.MonkeyPatch
):
    async def fail(robot, cwd):
        raise PreviewError("Genesis can't read go2.urdf")

    monkeypatch.setattr(studio.previewer, "robot", fail)
    message = error(call("describe_robot", experiment=SPEC_ID))
    assert "Genesis can't read go2.urdf" in message


def test_the_workspace_isnt_switched_while_a_run_is_training(
    call, workspace: Workspace, tmp_path_factory
):
    other = tmp_path_factory.mktemp("other")
    # The run manager isn't started here, so the run waits in the queue
    run = result(call("start_run", experiment=SPEC_ID))
    message = error(call("open_workspace", path=str(other)))
    assert "Stop it before switching" in message
    listed = result(call("list_experiments"))
    assert listed["workspace"] == str(workspace.root)
    assert result(call("get_run", run_id=run["id"]))["status"] == "queued"


def test_deleting_an_experiment(call, studio: Studio, trash: Path):
    studio.lifetime.page_seen("page", unsaved_edits=True)
    assert "unsaved edits" in error(call("delete_experiment", experiment=SPEC_ID))
    assert not list(trash.iterdir())

    studio.lifetime.page_seen("page", unsaved_edits=False)
    result(call("delete_experiment", experiment=SPEC_ID))
    assert [file.name for file in trash.iterdir()] == ["go2.json"]


def test_the_workspace_isnt_switched_while_there_are_unsaved_edits(
    call, studio: Studio, workspace: Workspace, tmp_path_factory
):
    other = str(tmp_path_factory.mktemp("other"))
    studio.lifetime.page_seen("page", unsaved_edits=True)
    assert "unsaved edits" in error(call("open_workspace", path=other))
    assert studio.workspace_path == str(workspace.root)
    # Nothing is lost by opening the one that's open
    result(call("open_workspace", path=str(workspace.root)))


def test_recent_workspaces_are_listed_with_none_open(workspace: Workspace):
    settings = Settings()
    settings.opened(workspace.root)
    server = create_mcp_server(Studio(None, settings))

    async def scenario():
        async with Client(server) as client:
            return await client.call_tool("list_experiments", {})

    listed = result(asyncio.run(scenario()))
    assert listed["workspace"] is None
    assert listed["recent_workspaces"] == [str(workspace.root)]


def test_exporting_a_spec_to_code(call, workspace: Workspace):
    # Left out, the folder is named after the spec, beside its folder
    exported = result(call("export_to_code", experiment=SPEC_ID))
    assert exported["folder"] == "go2"
    assert "environment.py" in exported["files"]
    assert exported["experiment_id"] == "code:go2"
    assert (workspace.root / "go2" / "train.py").exists()

    # A project already there isn't written over unless asked
    assert "already has a project" in error(call("export_to_code", experiment=SPEC_ID))
    again = call("export_to_code", experiment=SPEC_ID, folder="go2", overwrite=True)
    assert result(again)["folder"] == "go2"


def test_searching_and_describing_the_catalog(call):
    found = result(call("search_catalog", query="height", category="reward"))
    assert "rewards.base_height" in [entry["name"] for entry in found]
    assert all(entry["category"] == "reward" for entry in found)

    described = result(call("describe", name="rewards.base_height"))
    assert described["kind"] == "function"
    assert "target_height" in described["params"]

    manager = result(call("describe", name="RewardManager"))
    assert manager["kind"] == "manager"
    assert "nothing named" in error(call("describe", name="rewards.nope"))

    (stopped,) = result(call("search_catalog", query="when_stopped"))
    assert stopped["category"] == "condition"
    assert stopped["name"] == "VelocityCommandManager.when_stopped"
    condition = result(call("describe", name=stopped["name"]))
    assert "threshold" in condition["params"]


def test_writing_your_own_function(call):
    written = result(
        call(
            "write_code", experiment=SPEC_ID, module="level_rewards", source=MY_REWARDS
        )
    )
    del written["revision"]
    assert written == {
        "error": None,
        # Not in a module named for one kind, like rewards, so it can be used as any
        "functions": {"level_rewards.stay_upright": "any"},
    }

    # The spec's own modules are in its catalog, found by their tags. A function in one can be
    # a reward, but never a manager or an event.
    for category, is_found in [("reward", True), ("manager", False), ("event", False)]:
        found = result(
            call(
                "search_catalog",
                query="posture",
                category=category,
                experiment=SPEC_ID,
            )
        )
        names = [entry["name"] for entry in found]
        assert ("level_rewards.stay_upright" in names) == is_found

    assert result(call("read_code", experiment=SPEC_ID))["modules"] == ["level_rewards"]


def test_a_module_that_doesnt_import_is_reported(call):
    written = result(
        call("write_code", experiment=SPEC_ID, module="broken", source="x = (\n")
    )
    assert written["error"]["message"].startswith("SyntaxError")
    assert written["error"]["line"] == 1


def test_a_module_cant_hide_a_built_in_one(call):
    message = error(call("write_code", experiment=SPEC_ID, module="rewards", source=""))
    assert "built-in" in message


def test_starting_and_stopping_a_run(call):
    # The run manager isn't started here, so the run waits in the queue
    run = result(call("start_run", experiment=SPEC_ID, device="cpu"))
    # The spec's own defaults
    assert (run["num_envs"], run["max_iterations"]) == (64, 10)
    assert run["status"] == "queued"

    assert result(call("get_run", run_id=run["id"]))["output"] == []
    assert [r["id"] for r in result(call("list_runs"))] == [run["id"]]
    trained = result(call("read_run_spec", run_id=run["id"]))
    assert trained["spec"]["name"] == "go2"
    assert trained["git"] == []
    assert result(call("stop_run", run_id=run["id"]))["status"] == "stopped"
    assert "no run" in error(call("get_run", run_id="nope"))
    assert "no checkpoint" in error(call("resume_run", run_id=run["id"]))


@pytest.mark.parametrize("setting", ["num_envs", "max_iterations"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_run_needs_positive_counts(call, setting: str, value: int):
    message = error(call("start_run", experiment=SPEC_ID, **{setting: value}))
    assert "greater than 0" in message
    assert result(call("list_runs")) == []


def test_a_runs_metrics_are_summarized(call, studio: Studio):
    run = result(call("start_run", experiment=SPEC_ID, device="cpu"))
    write_events(Path(run["log_dir"]), range(100))

    metrics = result(call("run_metrics", run_id=run["id"], points=10))
    reward = metrics["metrics"]["Train/mean_reward"]
    assert reward["steps"] == 100
    assert reward["last"] == [99, 49.5]
    assert reward["min"] == 0 and reward["max"] == 49.5
    assert 10 <= len(reward["points"]) <= 11
    assert reward["points"][-1] == [99, 49.5]
    assert metrics["metrics"]["Train/mean_episode_length"] == {"steps": 0}
    assert {"name": "Rewards", "tags": ["Rewards / height_target"]} in metrics["tags"]


def test_it_answers_at_mcp_like_the_rest_of_the_studio(workspace: Workspace):
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {"accept": "application/json, text/event-stream"}
    with TestClient(create_app(workspace), base_url="http://127.0.0.1:8765") as client:
        response = client.post("/mcp", json=initialize, headers=headers)
        assert response.status_code == 200
        assert "genesis-forge-studio" in response.text

        # A page on another site can't reach the tools
        response = client.post(
            "/mcp",
            json=initialize,
            headers={**headers, "origin": "https://evil.example"},
        )
        assert response.status_code == 403


def test_the_catalog_has_everything_a_spec_can_name(call):
    for category, name in {
        "sensor": "Raycaster",
        "pattern": "GridPattern",
        "subterrain": "Stairs",
        "value": "NoisyValue",
        "option": "sim",
    }.items():
        found = result(call("search_catalog", category=category))
        assert name in [entry["name"] for entry in found]
        assert result(call("describe", name=name))["kind"] == category
    layout = result(call("describe", name="TerrainLayout"))
    assert "subterrain_size" in layout["params"]


def test_the_catalog_has_the_curriculum(call):
    def names(category: str) -> list[str]:
        found = result(call("search_catalog", category=category))
        return [entry["name"] for entry in found]

    assert "curriculum.reward_weight" in names("curriculum")
    assert "curriculum.reward_at_least" not in names("curriculum")
    assert "curriculum.reward_at_least" in names("condition")
    level = result(call("describe", name="curriculum.terrain_level"))
    assert level["methods"] == ["subterrain"]


def test_adding_a_robot_that_comes_with_the_studio(call, workspace: Workspace):
    robots = result(call("list_robots", experiment=SPEC_ID))
    robot = robots["bundled"][0]["id"]
    added = result(call("add_bundled_robot", experiment=SPEC_ID, robot=robot))
    assert (workspace.root / "specs" / added["file"]).is_file()
    assert "no robot" in error(
        call("add_bundled_robot", experiment=SPEC_ID, robot="nope")
    )


def test_tools_that_replace_things_say_so(studio: Studio):
    async def scenario():
        async with Client(create_mcp_server(studio)) as client:
            return (await client.list_tools()).tools

    hints = {tool.name: tool.annotations for tool in asyncio.run(scenario())}
    destructive = {name for name, hint in hints.items() if hint.destructive_hint}
    assert destructive == {
        "save_spec",
        "delete_experiment",
        "write_code",
        "export_to_code",
        "stop_run",
    }
    # These run the workspace's own code
    for name in ("read_spec", "check_build", "search_catalog", "try_function"):
        assert not hints[name].read_only_hint
