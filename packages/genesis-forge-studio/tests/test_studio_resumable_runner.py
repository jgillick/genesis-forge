"""Going on with training from a checkpoint, with rsl_rl's real runner and a tiny environment."""

import copy
from pathlib import Path

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.summary.writer import event_file_writer
from tensordict import TensorDict

from genesis_forge_studio.resumable_runner import ResumableRunner

NUM_ENVS = 4
NUM_OBSERVATIONS = 3
NETWORK = {"class_name": "MLPModel", "hidden_dims": [8], "activation": "elu"}
CFG = {
    "algorithm": {
        "class_name": "PPO",
        "num_learning_epochs": 1,
        "num_mini_batches": 1,
        "rnd_cfg": None,
        "symmetry_cfg": None,
    },
    "actor": {
        **NETWORK,
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
    },
    "critic": NETWORK,
    "num_steps_per_env": 2,
    "save_interval": 2,
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    "logger": "tensorboard",
}


class FakeCurriculum:
    """Counts what a curriculum would have changed."""

    def __init__(self):
        self.level = 0

    def state_dict(self) -> dict:
        return {"level": self.level}

    def load_state_dict(self, state: dict) -> None:
        self.level = state["level"]


class FakeEnv:
    """What rsl_rl asks of an environment, with no simulator behind it."""

    num_envs = NUM_ENVS
    num_actions = 2
    max_episode_length = 10
    device = "cpu"
    cfg = {}

    def __init__(self):
        self.unwrapped = self
        self.iteration = 0
        self.curriculum = FakeCurriculum()
        self.managers = {"curriculum": [self.curriculum]}
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long)
        #: The curriculum's level each time the environment was reset
        self.levels_at_reset = []

    def get_observations(self) -> TensorDict:
        observations = torch.randn(NUM_ENVS, NUM_OBSERVATIONS)
        return TensorDict({"policy": observations}, batch_size=[NUM_ENVS])

    def reset(self):
        self.levels_at_reset.append(self.curriculum.level)
        return self.get_observations(), {}

    def step(self, actions: torch.Tensor):
        rewards = torch.zeros(NUM_ENVS)
        dones = torch.zeros(NUM_ENVS, dtype=torch.long)
        return self.get_observations(), rewards, dones, {}


@pytest.fixture(autouse=True)
def numbered_as_in_a_new_process(monkeypatch: pytest.MonkeyPatch):
    """
    TensorBoard numbers a process's log files, and reads them sorted by name, where 10 comes before
    9. Earlier tests make log files too, so start from 0 like a training process does.
    """
    counter = event_file_writer.AtomicCounter(0)
    monkeypatch.setattr(event_file_writer, "_global_uid", counter)


def make_runner(log_dir: Path) -> ResumableRunner:
    return ResumableRunner(FakeEnv(), copy.deepcopy(CFG), str(log_dir), device="cpu")


def test_training_goes_on_from_a_checkpoint(tmp_path: Path):
    first = make_runner(tmp_path)
    first.env.curriculum.level = 3
    # This trains iterations 0 to 5, and saves checkpoints at 0, 2, 4 and 5
    first.learn(num_learning_iterations=6)

    resumed = make_runner(tmp_path)
    next_iteration = resumed.resume(tmp_path / "model_2.pt")
    assert next_iteration == 3
    assert resumed.env.iteration == 3
    assert resumed.env.curriculum.level == 3
    # The episodes start once the curriculum has its values back
    assert resumed.env.levels_at_reset == [3]
    saved = torch.load(tmp_path / "model_2.pt", weights_only=True)
    for name, weights in saved["actor_state_dict"].items():
        assert torch.equal(resumed.alg.save()["actor_state_dict"][name], weights)

    # Up to the same total as the first run: iterations 3 to 5
    resumed.learn(num_learning_iterations=6 - next_iteration)
    assert resumed.current_learning_iteration == 5
    events = EventAccumulator(str(tmp_path), size_guidance={"scalars": 0}).Reload()
    steps = [event.step for event in events.Scalars("Loss/value")]
    # Each iteration is only charted once
    assert steps == [0, 1, 2, 3, 4, 5]


def test_a_checkpoint_from_before_curricula_were_saved(tmp_path: Path):
    runner = make_runner(tmp_path)
    runner.learn(num_learning_iterations=1)
    checkpoint = tmp_path / "model_0.pt"
    saved = torch.load(checkpoint, weights_only=True)
    torch.save({**saved, "infos": None}, checkpoint)

    resumed = make_runner(tmp_path)
    assert resumed.resume(checkpoint) == 1
    assert resumed.env.curriculum.level == 0


def test_a_checkpoint_that_runs_code_isnt_loaded(tmp_path: Path):
    proof = tmp_path / "it-ran"

    class Planted:
        def __reduce__(self):
            return (Path.touch, (proof,))

    checkpoint = tmp_path / "model_0.pt"
    torch.save({"iter": 0, "infos": Planted()}, checkpoint)
    with pytest.raises(ValueError, match="could run code"):
        make_runner(tmp_path).resume(checkpoint)
    assert not proof.exists()
