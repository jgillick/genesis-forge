"""Checking that wandb can log before a run that uses it starts."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from genesis_forge_studio.wandb_logging import logs_to_wandb, prepare_wandb


@pytest.fixture(autouse=True)
def no_wandb_dir(monkeypatch: pytest.MonkeyPatch):
    # Set it first, so that what the test sets is undone
    monkeypatch.setenv("WANDB_DIR", "")
    monkeypatch.delenv("WANDB_DIR")


class UsageError(Exception):
    pass


def have_wandb(monkeypatch: pytest.MonkeyPatch, mode: str, logged_in: bool) -> None:
    def api() -> None:
        # The real one does this too
        if not logged_in:
            raise UsageError("No API key configured")

    fake = SimpleNamespace(
        setup=lambda: SimpleNamespace(settings=SimpleNamespace(mode=mode)),
        Api=api,
        errors=SimpleNamespace(UsageError=UsageError),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({}, False),
        ({"logger": "tensorboard"}, False),
        ({"logger": "wandb", "wandb_project": "go2"}, True),
        ({"logger": {"class_name": "WandbLogWriter", "project_name": "go2"}}, True),
    ],
)
def test_which_configs_log_to_wandb(cfg: dict, expected: bool):
    assert logs_to_wandb(cfg) is expected


def test_wandb_not_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # None makes the import fail as if it weren't there
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(SystemExit, match="isn't installed"):
        prepare_wandb(tmp_path / "run")


def test_not_logged_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    have_wandb(monkeypatch, mode="online", logged_in=False)
    with pytest.raises(SystemExit, match="wandb login"):
        prepare_wandb(tmp_path / "run")


@pytest.mark.parametrize(("mode", "logged_in"), [("online", True), ("offline", False)])
def test_ready_to_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str, logged_in: bool
):
    have_wandb(monkeypatch, mode, logged_in)
    prepare_wandb(tmp_path / "run")
    # Outside the run's folder, where rsl_rl looks for videos to upload
    assert os.environ["WANDB_DIR"] == str(tmp_path)
