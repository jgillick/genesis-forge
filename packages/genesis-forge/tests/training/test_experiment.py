import pytest

from genesis_forge.training import Experiment


def touch(path):
    path.write_bytes(b"")
    return path


def test_create_makes_the_log_dir_and_saves_the_cfg(tmp_path):
    cfg = {"algorithm": {"learning_rate": 1e-3}}
    exp = Experiment.create("run", cfg, root=tmp_path)

    assert exp.name == "run"
    assert exp.log_dir == tmp_path / "run"
    assert exp.cfg is cfg
    assert exp.checkpoint is None
    assert (exp.log_dir / Experiment.CONFIG_FILENAME).is_file()


def test_create_deletes_an_earlier_run(tmp_path):
    old = Experiment.create("run", {"old": True}, root=tmp_path)
    touch(old.log_dir / "model_0.pt")

    new = Experiment.create("run", {"old": False}, root=tmp_path)
    assert not (new.log_dir / "model_0.pt").exists()


def test_create_without_a_cfg_saves_it_later(tmp_path):
    exp = Experiment.create("run", root=tmp_path)
    assert not (exp.log_dir / Experiment.CONFIG_FILENAME).exists()

    exp.save_cfg({"rollouts": 16})
    assert exp.cfg == {"rollouts": 16}
    assert (exp.log_dir / Experiment.CONFIG_FILENAME).is_file()


def test_load_reads_the_cfg_and_the_latest_checkpoint(tmp_path):
    exp = Experiment.create("run", {"seed": 1}, root=tmp_path)
    for name in ("model_9.pt", "model_100.pt", "model_20.pt", "model_best.pt"):
        touch(exp.log_dir / name)

    loaded = Experiment.load("run", root=tmp_path)
    assert loaded.cfg == {"seed": 1}
    assert loaded.checkpoint == exp.log_dir / "model_100.pt"


def test_load_the_latest_skrl_checkpoint(tmp_path):
    exp = Experiment.create("run", {}, root=tmp_path)
    (exp.log_dir / "checkpoints").mkdir()
    for name in ("agent_1000.pt", "agent_3000.pt", "best_agent.pt"):
        touch(exp.log_dir / "checkpoints" / name)
    touch(exp.log_dir / "model_9000.pt")

    loaded = Experiment.load(
        "run", root=tmp_path, checkpoint_pattern="checkpoints/agent_*.pt"
    )
    assert loaded.checkpoint == exp.log_dir / "checkpoints" / "agent_3000.pt"


def test_latest_checkpoint_with_text_after_the_number(tmp_path):
    for name in ("rl_model_500_steps.zip", "rl_model_2000_steps.zip"):
        touch(tmp_path / name)

    latest = Experiment.latest_checkpoint(tmp_path, "rl_model_*_steps.zip")
    assert latest == tmp_path / "rl_model_2000_steps.zip"


def test_latest_checkpoint_with_a_leading_dot_slash(tmp_path):
    touch(tmp_path / "model_3.pt")
    assert (
        Experiment.latest_checkpoint(tmp_path, "./model_*.pt")
        == tmp_path / "model_3.pt"
    )


@pytest.mark.parametrize(
    "pattern", ["model.pt", "model_*_*.pt", "model_?*.pt", "model_[0-9]*.pt"]
)
def test_latest_checkpoint_needs_one_star(tmp_path, pattern):
    with pytest.raises(ValueError, match="exactly one"):
        Experiment.latest_checkpoint(tmp_path, pattern)


def test_load_a_named_checkpoint(tmp_path):
    exp = Experiment.create("run", {}, root=tmp_path)
    touch(exp.log_dir / "model_9.pt")
    touch(exp.log_dir / "model_100.pt")

    loaded = Experiment.load("run", checkpoint="model_9.pt", root=tmp_path)
    assert loaded.checkpoint == exp.log_dir / "model_9.pt"


def test_load_a_checkpoint_by_full_path(tmp_path):
    Experiment.create("run", {}, root=tmp_path)
    elsewhere = touch(tmp_path / "policy.pt")

    loaded = Experiment.load("run", checkpoint=elsewhere, root=tmp_path)
    assert loaded.checkpoint == elsewhere


def test_load_a_checkpoint_by_path_from_the_working_directory(tmp_path, monkeypatch):
    exp = Experiment.create("run", {}, root=tmp_path / "logs")
    touch(exp.log_dir / "model_9.pt")
    monkeypatch.chdir(tmp_path)

    loaded = Experiment.load("run", checkpoint="logs/run/model_9.pt", root="logs")
    assert loaded.checkpoint.resolve() == (exp.log_dir / "model_9.pt").resolve()


@pytest.mark.parametrize("name", ["", ".", "..", "../elsewhere"])
def test_create_refuses_a_name_outside_the_root(tmp_path, name):
    root = tmp_path / "logs"
    root.mkdir()
    keep = touch(root / "keep.txt")

    with pytest.raises(ValueError, match="must name a folder inside"):
        Experiment.create(name, {}, root=root)
    assert keep.exists()


def test_create_a_nested_name(tmp_path):
    exp = Experiment.create("sweep/run1", {"seed": 2}, root=tmp_path)
    touch(exp.log_dir / "model_0.pt")

    loaded = Experiment.load("sweep/run1", root=tmp_path)
    assert loaded.log_dir == tmp_path / "sweep" / "run1"
    assert loaded.cfg == {"seed": 2}


def test_load_a_missing_experiment(tmp_path):
    with pytest.raises(FileNotFoundError, match="No experiment named 'nope'"):
        Experiment.load("nope", root=tmp_path)


def test_load_without_checkpoints(tmp_path):
    Experiment.create("run", {}, root=tmp_path)
    with pytest.raises(FileNotFoundError, match="No checkpoints matching"):
        Experiment.load("run", root=tmp_path)


@pytest.mark.parametrize("checkpoint", ["", "checkpoints"])
def test_load_refuses_a_folder_as_the_checkpoint(tmp_path, checkpoint):
    exp = Experiment.create("run", {}, root=tmp_path)
    (exp.log_dir / "checkpoints").mkdir()

    with pytest.raises(FileNotFoundError, match="Couldn't find the checkpoint"):
        Experiment.load("run", checkpoint=checkpoint, root=tmp_path)


def test_load_a_missing_checkpoint(tmp_path):
    Experiment.create("run", {}, root=tmp_path)
    with pytest.raises(FileNotFoundError, match="model_5.pt"):
        Experiment.load("run", checkpoint="model_5.pt", root=tmp_path)


def test_load_error_shows_the_full_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as error:
        Experiment.load("nope")
    assert str(tmp_path / "logs" / "nope" / "cfgs.pkl") in str(error.value)
