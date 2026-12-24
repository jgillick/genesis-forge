"""Exporting RSL-RL policies to ONNX, checked with models that RSL-RL makes itself."""

import inspect

import pytest
import torch
from rsl_rl.models import MLPModel, RNNModel
from tensordict import TensorDict

from genesis_forge.deployment import ExportError
from genesis_forge.training import rsl_rl

NUM_OBSERVATIONS = 5
NUM_ACTIONS = 3
GROUP = "policy"


def make_policy(rnn_type: str | None = None, obs_normalization: bool = True):
    """An untrained policy, with a normalizer that has seen some observations."""
    torch.manual_seed(0)
    observations = TensorDict({GROUP: torch.zeros(1, NUM_OBSERVATIONS)}, batch_size=[1])
    options = {
        "obs": observations,
        "obs_groups": {"actor": [GROUP]},
        "obs_set": "actor",
        "output_dim": NUM_ACTIONS,
        "hidden_dims": [8],
        "obs_normalization": obs_normalization,
    }
    if rnn_type is None:
        policy = MLPModel(**options)
    else:
        policy = RNNModel(
            **options, rnn_type=rnn_type, rnn_hidden_dim=8, rnn_num_layers=2
        )
    if obs_normalization:
        seen = torch.randn(64, NUM_OBSERVATIONS) * 5.0 + 2.0
        policy.obs_normalizer.update(seen)
    return policy.eval()


@pytest.mark.parametrize("rnn_type", [None, "lstm", "gru"])
def test_the_exported_policy_matches(rnn_type, tmp_path):
    policy = make_policy(rnn_type)
    policy_file = rsl_rl._export_onnx(policy, tmp_path)
    rsl_rl._check_onnx(policy, GROUP, policy_file)


@pytest.mark.parametrize("rnn_type", [None, "lstm"])
def test_older_and_newer_versions_of_rsl_rl(rnn_type, tmp_path, monkeypatch):
    """RSL-RL's as_onnx needs a verbose argument up to 5.5.1, and refuses one after that."""
    policy = make_policy(rnn_type)
    as_onnx = policy.as_onnx
    needs_verbose = "verbose" in inspect.signature(as_onnx).parameters

    def older(verbose):
        return as_onnx(verbose) if needs_verbose else as_onnx()

    def newer():
        return as_onnx(False) if needs_verbose else as_onnx()

    for version in (older, newer):
        monkeypatch.setattr(policy, "as_onnx", version)
        policy_file = rsl_rl._export_onnx(policy, tmp_path)
        rsl_rl._check_onnx(policy, GROUP, policy_file)


@pytest.mark.parametrize("rnn_type", [None, "lstm", "gru"])
def test_a_policy_with_other_weights_is_refused(rnn_type, tmp_path):
    policy = make_policy(rnn_type)
    policy_file = rsl_rl._export_onnx(policy, tmp_path)
    with torch.no_grad():
        next(policy.mlp.parameters()).add_(0.1)
    with pytest.raises(ExportError, match="doesn't match the trained one"):
        rsl_rl._check_onnx(policy, GROUP, policy_file)


def test_an_export_without_the_normalizer_is_refused(tmp_path):
    """The policy was trained on normalized observations, so it needs them on the robot too."""
    policy = make_policy()
    without = make_policy(obs_normalization=False)
    without.mlp.load_state_dict(policy.mlp.state_dict())
    policy_file = rsl_rl._export_onnx(without, tmp_path)
    with pytest.raises(ExportError, match="doesn't match the trained one"):
        rsl_rl._check_onnx(policy, GROUP, policy_file)


def test_a_recurrent_policy_that_forgets_is_refused(tmp_path, monkeypatch):
    """The check has to run more than one step, or it wouldn't notice."""
    policy = make_policy("lstm")
    policy_file = rsl_rl._export_onnx(policy, tmp_path)
    forward = policy.forward

    def forgetful(*args, **kwargs):
        policy.reset()
        return forward(*args, **kwargs)

    monkeypatch.setattr(policy, "forward", forgetful)
    with pytest.raises(ExportError, match="at step 1"):
        rsl_rl._check_onnx(policy, GROUP, policy_file)
