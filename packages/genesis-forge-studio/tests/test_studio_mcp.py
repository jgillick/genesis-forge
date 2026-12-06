"""The MCP server: the tools an AI assistant works on experiments with, and who can reach them."""

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from mcp.client import Client
from test_studio_metrics import write_events

from genesis_forge_studio.mcp_server import create_mcp_server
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
    spec = result(call("read_spec", experiment=SPEC_ID))["spec"]
    spec["name"] = "renamed"
    assert "errors" in result(call("save_spec", experiment=SPEC_ID, spec=spec))
    saved = json.loads((workspace.root / "specs" / "go2.json").read_text())
    assert saved["name"] == "renamed"


def test_a_spec_that_cant_be_read_isnt_saved(call, workspace: Workspace):
    before = (workspace.root / "specs" / "go2.json").read_text()
    message = error(call("save_spec", experiment=SPEC_ID, spec={"scene": 1}))
    assert "schema_version" in message
    assert (workspace.root / "specs" / "go2.json").read_text() == before


def test_the_studios_errors_reach_the_assistant(call):
    assert "no experiment 'spec:nope.json'" in error(
        call("read_spec", experiment="spec:nope.json")
    )
    assert "isn't a spec" in error(call("read_spec", experiment="code:walker"))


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


def test_writing_your_own_function(call):
    written = result(
        call(
            "write_code", experiment=SPEC_ID, module="level_rewards", source=MY_REWARDS
        )
    )
    assert written == {
        "error": None,
        # Not in a module named for one kind, like rewards, so it can be used as any
        "functions": {"level_rewards.stay_upright": "any"},
    }
    # The spec's own modules are in its catalog, found by their tags, and in every kind
    found = result(
        call("search_catalog", query="posture", category="reward", experiment=SPEC_ID)
    )
    assert "level_rewards.stay_upright" in [entry["name"] for entry in found]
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
    assert result(call("stop_run", run_id=run["id"]))["status"] == "stopped"
    assert "no run" in error(call("get_run", run_id="nope"))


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
