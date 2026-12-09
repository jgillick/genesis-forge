import genesis as gs
import pytest
import torch

from genesis_forge.training import play_parser, run_policy, train_parser


class FakeEnv:
    """Steps until `stop_after` steps, then raises `error`."""

    def __init__(self, stop_after: int, error: BaseException):
        self.stop_after = stop_after
        self.error = error
        self.steps = 0
        self.closed = False

    def reset(self):
        return torch.zeros(1, 3), {}

    def step(self, actions):
        if self.steps == self.stop_after:
            raise self.error
        self.steps += 1
        return torch.full((1, 3), float(self.steps)), torch.zeros(1), None, {}

    def close(self):
        self.closed = True


def test_run_policy_feeds_each_observation_to_the_policy():
    seen = []

    def policy(obs):
        seen.append(obs[0, 0].item())
        return torch.zeros(1, 2)

    env = FakeEnv(stop_after=3, error=KeyboardInterrupt())
    run_policy(env, policy)

    assert seen == [0.0, 1.0, 2.0, 3.0]
    assert env.closed


def test_run_policy_stops_when_the_viewer_is_closed():
    env = FakeEnv(stop_after=2, error=gs.GenesisException("Viewer closed."))
    run_policy(env, lambda obs: obs)
    assert env.closed


def test_run_policy_raises_other_errors_and_still_closes():
    env = FakeEnv(stop_after=1, error=gs.GenesisException("Something else"))
    with pytest.raises(gs.GenesisException, match="Something else"):
        run_policy(env, lambda obs: obs)
    assert env.closed


def test_train_parser_defaults_and_flags():
    parser = train_parser(exp_name="go2", max_iterations=155)
    args = parser.parse_args([])
    assert (args.num_envs, args.max_iterations, args.device, args.exp_name) == (
        4096,
        155,
        "gpu",
        "go2",
    )

    args = parser.parse_args(["-n", "16", "-i", "1", "-d", "cpu", "-e", "smoke"])
    assert (args.num_envs, args.max_iterations, args.device, args.exp_name) == (
        16,
        1,
        "cpu",
        "smoke",
    )


def test_play_parser_defaults_and_flags():
    parser = play_parser(exp_name="go2")
    args = parser.parse_args([])
    assert (args.device, args.exp_name, args.checkpoint) == ("gpu", "go2", None)

    args = parser.parse_args(["--checkpoint", "model_9.pt"])
    assert args.checkpoint == "model_9.pt"
