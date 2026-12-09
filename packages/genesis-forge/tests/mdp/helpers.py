"""Shared by the MDP function tests."""

import torch


def built(fn, env, **params):
    """
    Bind an MDP function to the environment and build it, as its manager would.

    Any params given are set before the build, the way a config would have passed them
    to the constructor, so `built(fn, env, entity=robot)` stands in for
    `fn = my_fn(entity=robot)`.
    """
    for name, value in params.items():
        object.__setattr__(fn, name, value)
    fn.context(env)
    fn.safe_build()
    return fn


class FakeVelCmd:
    """Stands in for a VelocityCommandManager, holding a fixed command."""

    def __init__(self, command, range=None):
        self.command = command
        self.range = range or {
            "lin_vel_x": (-1.0, 1.0),
            "lin_vel_y": (-1.0, 1.0),
            "ang_vel_z": (-1.0, 1.0),
        }

    def stopped_envs(self, threshold: float = 0.01) -> torch.Tensor:
        return torch.norm(self.command, dim=1) <= threshold
