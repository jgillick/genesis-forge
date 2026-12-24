"""
Manager classes for Genesis Forge environments.

Each manager owns one aspect of the RL loop and self-registers with the
environment on construction (via ``super().__init__(env, type="...")``).
Managers are created inside `ManagedEnvironment.config` and their
``build()``, ``step()``, and ``reset(envs_idx)`` hooks are called
automatically by the environment.

Available managers:
- `RewardManager` — weighted reward components
- `TerminationManager` — episode termination/truncation conditions
- `ObservationManager` — observation space definition
- `PositionActionManager` / `PositionWithinLimitsActionManager` — joint position actions
- `VelocityActionManager` — joint velocity actions (e.g. continuously-rotating wheels)
- `TorqueActionManager` — joint torque actions, bypassing the PD controller
- `ActuatorManager` — PD controller gains and default joint positions
- `EntityManager` — deprecated: pass ``entity`` to an MDP function instead
- `EventManager` — startup, reset and interval events: randomization, reset poses, pushes
- `CurriculumManager` — changes rewards, params, commands and terrain levels as training progresses
- `ContactManager` — per-link contact force tracking
- `TerrainManager` — terrain height queries and bounds
- `Monitor` / `DofMonitor` / `PowerMonitor` / `ActuatorMonitor` — values calculated and logged each step
- `DelayBuffer` — per-env latency for actions and observations
- `CommandManager` / `VelocityCommandManager` / `Pose2dCommand` / `AttitudeCommandManager` — sampled command signals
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
    CurriculumMdpFn,
    DurationEventMdpFn,
    EventMdpFn,
    MdpFn,
    PerEnvCurriculumMdpFn,
    ResetMdpFn,
)
from .contact import ContactManager
from .curriculum import CurriculumManager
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
    "CurriculumManager",
    "CurriculumMdpFn",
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
    "PerEnvCurriculumMdpFn",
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
