"""Writing your own MDP functions in modules next to a spec."""

import pytest
from fastapi.testclient import TestClient

from genesis_forge_studio.server import create_app
from genesis_forge_studio.workspace import Workspace

SPEC_ID = "spec:specs/go2.json"


def reward_module(name: str, scale: float) -> str:
    return (
        "from dataclasses import dataclass\n"
        "from genesis_forge.managers.config import MdpFn\n\n"
        "@dataclass(kw_only=True, eq=False)\n"
        f"class {name}(MdpFn):\n"
        f'    """Reward {name}."""\n'
        f"    scale: float = {scale}\n\n"
        "    def __call__(self, env):\n"
        "        return env.robot.get_pos()[:, 2] * self.scale\n"
    )


@pytest.fixture
def client(workspace: Workspace):
    with TestClient(create_app(workspace), base_url="http://localhost") as client:
        yield client


def read(client: TestClient, module: str) -> dict:
    return client.get(f"/api/code/{module}", params={"experiment": SPEC_ID}).json()


def save(client: TestClient, module: str, source: str):
    """Save a module over the version that's there now."""
    based_on = read(client, module).get("revision")
    return client.put(
        f"/api/code/{module}",
        params={"experiment": SPEC_ID},
        json={"source": source, "based_on": based_on},
    )


def test_a_module_changed_since_it_was_opened_isnt_saved_over(client: TestClient):
    save(client, "studio_code_test_d", "x = 1\n")
    opened = read(client, "studio_code_test_d")
    save(client, "studio_code_test_d", "x = 2\n")

    reply = client.put(
        "/api/code/studio_code_test_d",
        params={"experiment": SPEC_ID},
        json={"source": "x = 3\n", "based_on": opened["revision"]},
    )
    assert reply.status_code == 409
    assert read(client, "studio_code_test_d")["source"] == "x = 2\n"


def test_saving_a_module_lists_its_functions(client: TestClient, workspace: Workspace):
    reply = save(client, "studio_code_test_a", reward_module("upright", 2.0)).json()
    revision = reply.pop("revision")
    assert read(client, "studio_code_test_a")["revision"] == revision
    assert reply == {
        "error": None,
        "functions": {"studio_code_test_a.upright": "any"},
    }
    assert (workspace.root / "specs" / "studio_code_test_a.py").exists()
    assert client.get("/api/code", params={"experiment": SPEC_ID}).json() == {
        "modules": ["studio_code_test_a"]
    }
    source = client.get(
        "/api/code/studio_code_test_a", params={"experiment": SPEC_ID}
    ).json()["source"]
    assert "class upright" in source


def test_two_folders_can_each_have_a_module_of_the_same_name(
    client: TestClient, workspace: Workspace
):
    other = workspace.root / "biped" / "spec.json"
    other.parent.mkdir()
    other.write_text((workspace.root / "specs" / "go2.json").read_text())
    folders = {SPEC_ID: "hop", "spec:biped/spec.json": "stride"}
    for experiment, function in folders.items():
        reply = client.put(
            "/api/code/my_shared_name",
            params={"experiment": experiment},
            json={"source": reward_module(function, 1.0), "based_on": None},
        ).json()
        assert list(reply["functions"]) == [f"my_shared_name.{function}"]

    for experiment, function in folders.items():
        catalog = client.get(
            "/api/registry",
            params={"experiment": experiment, "imports": "my_shared_name"},
        ).json()
        own = [n for n in catalog["functions"] if n.startswith("my_shared_name.")]
        assert own == [f"my_shared_name.{function}"]


def test_a_module_edited_outside_the_studio_is_imported_again(
    client: TestClient, workspace: Workspace
):
    params = {"experiment": SPEC_ID, "imports": "studio_code_test_e"}
    save(client, "studio_code_test_e", reward_module("before", 1.0))
    client.get("/api/registry", params=params)
    path = workspace.root / "specs" / "studio_code_test_e.py"
    path.write_text(reward_module("after", 1.0))
    functions = client.get("/api/registry", params=params).json()["functions"]
    assert "studio_code_test_e.after" in functions
    assert "studio_code_test_e.before" not in functions


def test_a_module_not_written_yet_has_no_source(client: TestClient):
    reply = client.get("/api/code/studio_code_test_new", params={"experiment": SPEC_ID})
    assert reply.json() == {
        "module": "studio_code_test_new",
        "source": None,
        "revision": None,
    }


def test_saving_again_imports_the_new_code(client: TestClient):
    save(client, "studio_code_test_b", reward_module("upright", 2.0))
    reply = save(client, "studio_code_test_b", reward_module("level", 3.0)).json()
    assert list(reply["functions"]) == ["studio_code_test_b.level"]

    # And the catalog the builder reads has it too, with the new default
    registry = client.get(
        "/api/registry",
        params={"experiment": SPEC_ID, "imports": "studio_code_test_b"},
    ).json()
    assert "studio_code_test_b.upright" not in registry["functions"]
    level = registry["functions"]["studio_code_test_b.level"]
    assert level["params"]["scale"]["default"] == 3.0


def test_an_error_is_reported_with_its_line(client: TestClient):
    syntax = save(
        client, "studio_code_test_c", "x = 1\ndef broken(:\n    pass\n"
    ).json()
    assert syntax["functions"] == {}
    assert syntax["error"]["line"] == 2

    raised = save(client, "studio_code_test_c", "x = 1\n\ny = undefined_name\n").json()
    assert raised["error"] == {
        "message": "NameError: name 'undefined_name' is not defined",
        "line": 3,
    }


def test_a_module_that_exits_doesnt_close_the_studio(client: TestClient):
    reply = save(client, "studio_code_test_f", "import sys\nsys.exit(3)\n").json()
    assert reply["error"]["line"] == 2
    assert client.get("/api/workspace").status_code == 200


def test_a_module_cant_hide_another(client: TestClient):
    reply = save(client, "json", "x = 1\n")
    assert reply.status_code == 400
    assert "already a module named 'json'" in reply.json()["detail"]


def test_a_module_cant_be_named_like_a_built_in_one(
    client: TestClient, workspace: Workspace
):
    reply = save(client, "rewards", "x = 1\n")
    assert reply.status_code == 400
    assert "built-in MDP module" in reply.json()["detail"]
    assert not (workspace.root / "specs" / "rewards.py").exists()


def test_a_module_name_has_to_be_one(client: TestClient):
    # A slash never reaches the handler: the router turns it away
    escaping = client.put(
        "/api/code/../escape",
        params={"experiment": SPEC_ID},
        json={"source": "x = 1\n", "based_on": None},
    )
    assert escaping.status_code in (404, 405)
    assert save(client, "my-rewards", "x = 1\n").status_code == 400
