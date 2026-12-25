"""The release rules in scripts/versions.py."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts" / "versions.py"
FORGE, RUNTIME, STUDIO = (
    "genesis-forge",
    "genesis-forge-runtime",
    "genesis-forge-studio",
)


class Repo:
    """What the rules read: the packages' versions, and git's tags."""

    def __init__(self):
        self.versions = {FORGE: "1.4.1", RUNTIME: "1.4.0", STUDIO: "0.1.0"}
        self.runtime_pin = f"{RUNTIME}>=1.4.0,<1.5"
        self.studio_needs = f"{FORGE}>=1.4.1,<1.5"
        self.tags: list[str] = []
        self.head_tags: list[str] = []
        self.uncommitted = ""

    def read_pyproject(self, package: str) -> dict:
        dependencies = {
            FORGE: ["numpy", self.runtime_pin],
            RUNTIME: ["numpy"],
            STUDIO: ["fastapi>=0.115", self.studio_needs],
        }
        return {
            "version": self.versions[package],
            "dependencies": dependencies[package],
        }

    def git(self, *args: str) -> str:
        if args[0] == "status":
            return self.uncommitted
        if args == ("tag", "--points-at", "HEAD"):
            return "\n".join(self.head_tags)
        if args == ("tag", "--list"):
            return "\n".join(self.tags)
        pattern = args[-1]
        return "\n".join(tag for tag in self.tags if Path(tag).match(pattern))


@pytest.fixture
def repo() -> Repo:
    return Repo()


@pytest.fixture
def rules(repo, monkeypatch):
    """The script, with a pretend repo."""
    spec = importlib.util.spec_from_file_location("versions", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "read_pyproject", repo.read_pyproject)
    monkeypatch.setattr(module, "git", repo.git)
    return module


def test_a_patch_of_one_package_follows_the_rules(rules, capsys):
    rules.check()
    assert "pinned genesis-forge-runtime>=1.4.0,<1.5" in capsys.readouterr().out


def test_the_packages_share_a_minor(rules, repo):
    repo.versions[RUNTIME] = "1.3.0"
    with pytest.raises(rules.ReleaseError, match="must share"):
        rules.check()


@pytest.mark.parametrize(
    "pin",
    [
        RUNTIME,
        f"{RUNTIME}>=1.4.0",
        f"{RUNTIME}>=1.3.0,<1.5",
        # The workspace's runtime is 1.4.0
        f"{RUNTIME}>=1.4.1,<1.5",
    ],
)
def test_a_wrong_runtime_pin(rules, repo, pin):
    repo.runtime_pin = pin
    with pytest.raises(rules.ReleaseError, match="should be"):
        rules.check()


def test_the_studio_waits_for_the_genesis_forge_it_needs(rules, repo):
    repo.versions[FORGE] = "1.4.0"
    with pytest.raises(rules.ReleaseError, match="Release a genesis-forge it accepts"):
        rules.bump(STUDIO, "0.1.0")
    repo.versions[FORGE] = "1.4.1"
    rules.bump(STUDIO, "0.1.0")


def test_only_the_studios_first_release_can_keep_its_version(rules, repo):
    repo.tags = [f"{STUDIO}-v0.0.9"]
    with pytest.raises(rules.ReleaseError, match="already 0.1.0"):
        rules.bump(STUDIO, "0.1.0")
    with pytest.raises(rules.ReleaseError, match="already 1.4.1"):
        rules.bump(FORGE, "1.4.1")


@pytest.mark.parametrize(
    "target, version, message",
    [
        ("all", "", "Give the new version"),
        ("all", "1.4.1", "already 1.4.1"),
        (FORGE, "1.5.0", "only ship a patch"),
        (RUNTIME, "2.0.0", "only ship a patch"),
        ("all", "1.4.9", "Tag v1.4.9 already exists"),
    ],
)
def test_versions_that_cant_be_released(rules, repo, target, version, message):
    repo.tags = ["v1.4.9"]
    with pytest.raises(rules.ReleaseError, match=message):
        rules.bump(target, version)


def test_versions_that_can_be_released(rules):
    rules.bump("all", "1.5.0")
    rules.bump(FORGE, "1.4.2")
    rules.bump(RUNTIME, "1.4.1")


def test_uncommitted_changes_stop_a_release(rules, repo):
    repo.uncommitted = " M README.md"
    with pytest.raises(rules.ReleaseError, match="not clean"):
        rules.bump("all", "1.5.0")


def test_which_tag_releases_a_package(rules, repo, capsys):
    repo.versions[RUNTIME] = "1.4.1"
    repo.tags = ["v1.4.1"]
    rules.find_tag("all")
    rules.find_tag(FORGE)
    # A package's own tag wins
    repo.tags.append(f"{FORGE}-v1.4.1")
    rules.find_tag(FORGE)
    assert capsys.readouterr().out.split() == ["v1.4.1", "v1.4.1", f"{FORGE}-v1.4.1"]
    with pytest.raises(rules.ReleaseError, match="just version-studio"):
        rules.find_tag(STUDIO)


def test_only_a_tagged_commit_is_released(rules, repo):
    with pytest.raises(rules.ReleaseError, match="HEAD must be tagged"):
        rules.check_tag(STUDIO)
    repo.head_tags = [f"{STUDIO}-v0.1.0"]
    rules.check_tag(STUDIO)
    # genesis-forge and its runtime are at different versions
    with pytest.raises(rules.ReleaseError, match="at one version"):
        rules.check_tag("all")
