"""Exporting a bundle with its RSL-RL policy, from the environment to the file on disk."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from genesis_forge.deployment import ExportError
from genesis_forge.training import export_rsl_rl_bundle, rsl_rl

NUM_OBSERVATIONS = 6
NUM_ACTIONS = 3


def make_policy(groups):
    """An untrained policy that observes these observation managers."""
    torch.manual_seed(0)
    observations = {name: torch.zeros(1, NUM_OBSERVATIONS) for name in groups}
    return MLPModel(
        obs=TensorDict(observations, batch_size=[1]),
        obs_groups={"actor": groups},
        obs_set="actor",
        output_dim=NUM_ACTIONS,
        hidden_dims=[8],
    ).eval()


@pytest.fixture
def export_policy(deployable_env, tmp_path, monkeypatch):
    """Export the environment with a policy, as if a checkpoint had been loaded."""

    def _export(policy, **options):
        runner = SimpleNamespace(get_inference_policy=lambda device: policy)
        monkeypatch.setattr(rsl_rl, "_load_runner", lambda env, exp: runner)
        env = SimpleNamespace(unwrapped=deployable_env)
        experiment = SimpleNamespace(checkpoint="logs/walk/model_100.pt")
        return export_rsl_rl_bundle(
            env, experiment, tmp_path / "walk.gfb", verbose=False, **options
        )

    return _export


def test_the_bundle_has_the_policy_and_where_it_came_from(
    export_policy, deployable_env
):
    policy = make_policy([deployable_env.observation_manager.name])
    bundle = export_policy(policy, additional_provenance={"robot": "go2"})
    assert bundle.policy_files[0] == "policy.onnx"
    provenance = bundle.manifest.provenance.additional
    assert provenance["checkpoint"] == "logs/walk/model_100.pt"
    assert provenance["framework"] == "rsl_rl"
    assert provenance["robot"] == "go2"


def test_a_policy_with_more_observations_is_refused(
    export_policy, deployable_env, tmp_path
):
    policy = make_policy([deployable_env.observation_manager.name, "camera"])
    with pytest.raises(ExportError, match="camera"):
        export_policy(policy)
    assert not (tmp_path / "walk.gfb").exists()


def test_nothing_is_written_for_a_policy_that_does_not_match(
    export_policy, deployable_env, tmp_path, monkeypatch
):
    policy = make_policy([deployable_env.observation_manager.name])
    export_onnx = rsl_rl._export_onnx

    def export_then_change(policy, folder):
        path = export_onnx(policy, folder)
        with torch.no_grad():
            next(policy.mlp.parameters()).add_(0.1)
        return path

    monkeypatch.setattr(rsl_rl, "_export_onnx", export_then_change)
    with pytest.raises(ExportError, match="doesn't match the trained one"):
        export_policy(policy)
    assert not (tmp_path / "walk.gfb").exists()
