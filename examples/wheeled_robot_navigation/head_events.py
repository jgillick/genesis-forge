"""Events for the head servos in spec.json."""

from dataclasses import dataclass

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers import ActuatorManager, EventMdpFn


@dataclass(kw_only=True, eq=False)
class hold_default_position(EventMdpFn):
    """
    Command joints to their default position. The policy never moves the servo that tilts the
    head, so without this it would hang loose.

    Args:
        actuator_manager: The actuators of the joints to hold. All environments are commanded,
                          so use this as an ``on_startup`` event.

    Tags: posture, joints
    """

    actuator_manager: ActuatorManager

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        self.actuator_manager.control_dofs_position(
            self.actuator_manager.default_dofs_pos
        )
