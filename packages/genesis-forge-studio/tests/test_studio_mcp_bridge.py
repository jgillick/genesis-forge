"""``gf-studio mcp``, which passes an assistant's calls on to the studio."""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from genesis_forge_studio import mcp_bridge
from genesis_forge_studio.mcp_bridge import Bridge, BridgeError
from genesis_forge_studio.running import (
    RunningStudio,
    StudioNotStarted,
    StudioRegistry,
)

STUDIO = RunningStudio("http://127.0.0.1:9", None, False, False, 1)


@pytest.fixture
def listing(monkeypatch):
    """Stand in for the process that lists the tools. Returns how to set what it prints."""
    result = subprocess.CompletedProcess([], 0, "", "")

    def set_output(stdout: str = "", stderr: str = "") -> list[bool]:
        runs = []
        result.stdout, result.stderr = stdout, stderr

        def run(*args, **kwargs):
            runs.append(True)
            return result

        monkeypatch.setattr(mcp_bridge.subprocess, "run", run)
        return runs

    return set_output


def test_the_tools_are_listed_once(listing):
    described = {"instructions": "how to", "tools": []}
    runs = listing(f"Genesis logged this\n{json.dumps(described)}\n")
    assert Bridge(None)._describe() == described
    assert Bridge(None)._describe() == described
    assert len(runs) == 1


def test_why_listing_them_failed_is_printed(listing, capsys):
    listing(stderr="ImportError: no genesis")
    with pytest.raises(SystemExit) as exited:
        mcp_bridge.run_bridge(None)
    assert exited.value.code == 1
    printed = capsys.readouterr()
    assert "ImportError: no genesis" in printed.err
    # The assistant reads messages from stdout
    assert printed.out == ""


def test_listing_them_doesnt_wait_forever(monkeypatch):
    def run(*args, timeout, **kwargs):
        raise subprocess.TimeoutExpired("python", timeout)

    monkeypatch.setattr(mcp_bridge.subprocess, "run", run)
    with pytest.raises(BridgeError, match="longer than 5 minutes"):
        Bridge(None)._describe()


def test_calls_made_together_start_one_studio(monkeypatch):
    started = []

    def start(self, *args):
        started.append(args)
        return STUDIO

    monkeypatch.setattr(
        StudioRegistry, "main", lambda self: STUDIO if started else None
    )
    monkeypatch.setattr(StudioRegistry, "start", start)

    async def call_twice():
        bridge = Bridge(None)
        return await asyncio.gather(bridge._find_or_start(), bridge._find_or_start())

    assert asyncio.run(call_twice()) == [STUDIO, STUDIO]
    assert started == [("background.log", "--background")]


def test_the_assistant_is_told_why_there_is_no_studio(monkeypatch, tmp_path: Path):
    def fail(self, *args):
        raise StudioNotStarted("the port is taken")

    monkeypatch.setattr(StudioRegistry, "main", lambda self: None)
    monkeypatch.setattr(StudioRegistry, "start", fail)
    with pytest.raises(BridgeError, match="the port is taken"):
        asyncio.run(Bridge(None)._find_or_start())
    # A workspace of its own isn't started, since the person chose how to run it
    with pytest.raises(BridgeError, match="gf-studio --workspace"):
        asyncio.run(Bridge(tmp_path)._find_or_start())


def test_a_lost_connection_is_reported(monkeypatch):
    """Nothing answers at the studio's address."""

    async def find(self):
        return STUDIO

    monkeypatch.setattr(Bridge, "_find_or_start", find)
    with pytest.raises(BridgeError, match="Calling a tool again starts it"):
        asyncio.run(Bridge(None)._call("list_runs", {}))
