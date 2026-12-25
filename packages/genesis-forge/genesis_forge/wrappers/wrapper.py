from collections.abc import Sequence
from typing import Any, TypeVar

import genesis as gs
import torch
from gymnasium import spaces

from genesis_forge.genesis_env import GenesisEnv

RenderFrame = TypeVar("RenderFrame")


class Wrapper:
    """
    The core wrapper class that provides the basic functionality for all wrappers.
    """

    env: GenesisEnv = None
    can_be_wrapped: bool = True

    def __init__(self, env: "GenesisEnv | Wrapper"):
        """Initialize the logging wrapper with the function to use for data logging."""
        assert env.can_be_wrapped, (
            f"An environment wrapped with {self.__class__.__name__} cannot be wrapped"
        )

        self.env = env
        if not isinstance(env, GenesisEnv) and not isinstance(env, Wrapper):
            raise TypeError(
                f"Expected env to be a `GenesisEnv` or `Wrapper` but got {type(env)}"
            )

    """
    Properties
    """

    @property
    def dt(self) -> float:
        """The time step of the environment."""
        return self.env.dt

    @property
    def num_envs(self) -> int:
        """The number of parallel environments."""
        return self.env.num_envs

    @property
    def scene(self) -> gs.Scene:
        """Get the environment scene."""
        return self.env.scene

    @property
    def robot(self) -> Any:
        """Get the environment robot."""
        return self.env.robot

    @property
    def num_actions(self) -> int:
        """The number of actions for each environment."""
        return self.env.num_actions

    @property
    def action_space(self) -> spaces:
        """The action space of the environment."""
        return self.env.action_space

    @property
    def num_observations(self) -> int:
        """The number of observations for each environment."""
        return self.env.num_observations

    @property
    def observation_space(self) -> spaces:
        """The observation space of the environment."""
        return self.env.observation_space

    @property
    def extras(self) -> dict:
        """
        The extras/infos dictionary that should be returned by the step and reset functions.
        This dictionary will be cleared at the start of every step.
        """
        return self.env.extras

    @property
    def steps_per_iteration(self) -> int | None:
        """
        The environment steps in each training iteration. See `GenesisEnv.steps_per_iteration`.
        """
        return self.unwrapped.steps_per_iteration

    @steps_per_iteration.setter
    def steps_per_iteration(self, steps: int | None):
        # Set on the environment itself, since an attribute set on a wrapper would hide it
        self.unwrapped.steps_per_iteration = steps

    @property
    def iteration(self) -> int:
        """
        The training iteration the most recent step belongs to. See `GenesisEnv.iteration`.
        """
        return self.unwrapped.iteration

    @iteration.setter
    def iteration(self, iteration: int):
        self.unwrapped.iteration = iteration

    @property
    def unwrapped(self) -> GenesisEnv:
        """Returns the base environment of the wrapper.

        This will be the bare `ManagedEnvironment` or `GenesisEnv` environment, underneath all layers of wrappers.
        """
        return self.env.unwrapped

    """
    Operations
    """

    def build(self) -> None:
        """
        Builds the scene and other supporting components necessary for the training environment.
        This assumes that the scene has already been constructed and assigned to the <env>.scene attribute.
        """
        self.env.build()

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Uses the `step` of the `env` that can be overwritten to change the returned data."""
        return self.env.step(actions)

    def reset(
        self,
        env_ids: torch.Tensor | Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Uses the `reset` of the `env` that can be overwritten to change the returned data."""
        return self.env.reset(env_ids)

    def get_observations(self) -> torch.Tensor:
        """Uses the `get_observations` of the `env` that can be overwritten to change the returned data."""
        return self.env.get_observations()

    def close(self):
        """Closes the wrapper and `env`."""
        return self.env.close()
