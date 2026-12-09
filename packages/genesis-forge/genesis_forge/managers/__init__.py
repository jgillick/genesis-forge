"""
Manager classes for Genesis Forge environments.

Each manager owns one aspect of the RL loop and self-registers with the
environment on construction (via ``super().__init__(env, type="...")``).
Managers are created inside :meth:`ManagedEnvironment.config` and their
``build()``, ``step()``, and ``reset(envs_idx)`` hooks are called
automatically by the environment.

Available managers:
- :class:`RewardManager` — weighted reward components
- :class:`TerminationManager` — episode termination/truncation conditions
- :class:`ObservationManager` — observation space definition
- :class:`PositionActionManager` / :class:`PositionWithinLimitsActionManager` — joint position actions
- :class:`VelocityActionManager` — joint velocity actions (e.g. continuously-rotating wheels)
- :class:`TorqueActionManager` — joint torque actions, bypassing the PD controller
- :class:`ActuatorManager` — PD controller gains and default joint positions
- :class:`EntityManager` — deprecated: pass ``entity`` to an MDP function instead
- :class:`EventManager` — events during an episode, such as random pushes
- :class:`ContactManager` — per-link contact force tracking
- :class:`TerrainManager` — terrain height queries and bounds
- :class:`Monitor` / :class:`DofMonitor` / :class:`PowerMonitor` / :class:`ActuatorMonitor` — values calculated and logged each step
- :class:`DelayBuffer` — per-env latency for actions and observations
- :class:`CommandManager` / :class:`VelocityCommandManager` / :class:`Pose2dCommand` / :class:`AttitudeCommandManager` — sampled command signals
"""

from .action.action_delay_buffer import ActionDelayBuffer
from .action.base import BaseActionManager
from .action.position_action_manager import PositionActionManager
from .action.position_within_limits import PositionWithinLimitsActionManager
from .action.torque_action_manager import TorqueActionManager
from .action.velocity_action_manager import VelocityActionManager
from .actuator import ActuatorManager
from .base import BaseManager
from .command import (
    AttitudeCommandManager,
    CommandManager,
    Pose2dCommand,
    VelocityCommandManager,
)
from .config import (
    DurationEventMdpFn,
    EventMdpFn,
    MdpFn,
    ResetMdpFn,
)
from .contact import ContactManager
from .delay_buffer import DelayBuffer
from .entity_manager import EntityManager
from .event import EventManager
from .monitor import (
    ActuatorMonitor,
    DofMonitor,
    Monitor,
    MonitorConfig,
    MonitorFn,
    MonitorReduction,
    MotorSpec,
    PowerMonitor,
)
from .observation_manager import ObservationManager
from .reward_manager import RewardManager
from .termination_manager import TerminationManager
from .terrain_manager import TerrainManager

__all__ = [
    "ActuatorManager",
    "ActuatorMonitor",
    "ActionDelayBuffer",
    "BaseActionManager",
    "BaseManager",
    "AttitudeCommandManager",
    "CommandManager",
    "ContactManager",
    "DelayBuffer",
    "DurationEventMdpFn",
    "EntityManager",
    "EventManager",
    "EventMdpFn",
    "MdpFn",
    "Monitor",
    "MonitorReduction",
    "MonitorFn",
    "MonitorConfig",
    "DofMonitor",
    "MotorSpec",
    "ObservationManager",
    "Pose2dCommand",
    "PositionActionManager",
    "PositionWithinLimitsActionManager",
    "PowerMonitor",
    "ResetMdpFn",
    "RewardManager",
    "TerminationManager",
    "TerrainManager",
    "TorqueActionManager",
    "VelocityActionManager",
    "VelocityCommandManager",
]
