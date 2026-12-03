from collections.abc import Callable
from typing import NotRequired, TypedDict, cast

import genesis as gs
import torch
from genesis.utils.geom import quat_to_R, quat_to_xyz

from genesis_forge.debug import DebugVisualizer
from genesis_forge.gamepads import Gamepad
from genesis_forge.genesis_env import GenesisEnv

from .command_manager import CommandManager, CommandRange, CommandRangeValue


class AttitudeCommandRange(TypedDict):
    pitch: CommandRangeValue
    roll: CommandRangeValue


class AttitudeDebugVisualizerConfig(TypedDict):
    """Defines the configuration for the debug visualizer."""

    arrow_offset: NotRequired[float]
    """How far above the robot's base the arrows start"""

    arrow_length: NotRequired[float]
    """The length of the arrows"""

    arrow_radius: NotRequired[float]
    """The radius of the shaft of the arrows"""

    commanded_color: NotRequired[tuple[float, float, float, float]]
    """The color of the commanded attitude arrow"""

    actual_color: NotRequired[tuple[float, float, float, float]]
    """The color of the robot's actual attitude arrow"""

    ##
    # DEPRECATED
    #
    envs_idx: NotRequired[list[int]]
    """Deprecated: the visualization is drawn in every rendered environment"""

    fps: NotRequired[int]
    """Deprecated: the visualization is drawn on every step"""


DEFAULT_VISUALIZER_CONFIG: AttitudeDebugVisualizerConfig = {
    "arrow_offset": 0.1,
    "arrow_length": 0.3,
    "arrow_radius": 0.015,
    "commanded_color": (0.0, 0.5, 0.0, 1.0),
    "actual_color": (0.0, 0.0, 0.5, 1.0),
}


class AttitudeCommandManager(CommandManager):
    """
    Generates a pitch and roll command for the robot's base from a uniform distribution,
    for robots that lean on purpose, like a quadruped bowing or leaning into a turn.

    The angles are in radians, and follow the right-hand rule about the base's y and x
    axes, as in Genesis's `quat_to_xyz(quat, rpy=True)`. With x forward and y left, a
    positive pitch tips the nose down, and a positive roll tips the right side down.

    Use it with the `rewards.command_tracking_attitude` reward. While the robot leans,
    the velocity rewards should measure in the heading frame (`frame="heading"`), so the
    lean isn't counted as motion along the wrong axis.

    !!! note "Debug Visualization"
        If you set `debug_visualizer` to True, two arrows point up from your robot's base:

        - GREEN ARROW: The way the base's top should face, at the commanded pitch and roll
        - BLUE ARROW: The way the base's top actually faces

        When the robot tracks the command, the arrows line up. If you're recording with a
        camera, these only render if the camera was created with
        `scene.add_camera(..., debug=True)`.

    Args:
        env: The environment to control
        range: The ranges of pitch and roll, in radians
        resample_time_sec: The time interval between changing the command,
                           or None to only change it on reset
        level_probability: The probability of an environment being commanded to stay
                           level (0.0 = never, 1.0 = always)
        debug_visualizer: Enable the debug visualization. To see it in camera renders or recorded
                          videos, the camera must be created with `debug=True`.
        debug_visualizer_cfg: The configuration for the debug visualizer

    Example::

        class MyEnv(ManagedEnvironment):
            def config(self):
                self.attitude_command = AttitudeCommandManager(
                    self,
                    range={
                        "pitch": (-0.3, 0.3),
                        "roll": (-0.2, 0.2),
                    },
                    level_probability=0.2,
                )

                RewardManager(
                    self,
                    cfg={
                        "tracking_attitude": {
                            "weight": 1.0,
                            "fn": rewards.command_tracking_attitude(
                                attitude_command=self.attitude_command,
                                entity_manager=self.robot_manager,
                            ),
                        },
                        # ... other rewards ...
                    },
                )

                ObservationManager(
                    self,
                    cfg={
                        "attitude_cmd": {"fn": self.attitude_command.observation},
                        # ... other observations ...
                    },
                )
    """

    def __init__(
        self,
        env: GenesisEnv,
        range: AttitudeCommandRange,
        resample_time_sec: float | None = 5.0,
        level_probability: float = 0.0,
        debug_visualizer: bool = False,
        debug_visualizer_cfg: AttitudeDebugVisualizerConfig | None = None,
    ):
        # Ensure the dict is ordered correctly with the expected keys
        # The resulting tensor is created in this order
        ordered = self.ordered_range(range, ["pitch", "roll"])

        super().__init__(env, range=ordered, resample_time_sec=resample_time_sec)
        self.level_probability = level_probability
        self.visualizer_cfg: AttitudeDebugVisualizerConfig = {
            **DEFAULT_VISUALIZER_CONFIG,
            **(debug_visualizer_cfg or {}),
        }
        self._debug = DebugVisualizer(
            env,
            enabled=debug_visualizer,
            envs_idx=self.visualizer_cfg.get("envs_idx"),
            fps=self.visualizer_cfg.get("fps"),
        )

    """
    Properties
    """

    @property
    def debug_visualizer(self) -> bool:
        """Whether the debug visualization is drawn. Turning it off hides it."""
        return self._debug.enabled

    @debug_visualizer.setter
    def debug_visualizer(self, enabled: bool):
        self._debug.enabled = enabled

    @property
    def range(self) -> dict[str, CommandRangeValue]:
        """The pitch and roll range dict, in radians."""
        return cast(dict[str, CommandRangeValue], self._range)

    @range.setter
    def range(self, range: CommandRange):
        """Update the pitch and roll ranges."""
        # `__set__` rather than `fset`, since a type checker can't follow the optional `fset`
        CommandManager.range.__set__(self, range)

    @property
    def pitch(self) -> torch.Tensor:
        """The commanded pitch, in radians. Shape is (num_envs,)."""
        return self.command[:, self._range_idx["pitch"]]

    @property
    def roll(self) -> torch.Tensor:
        """The commanded roll, in radians. Shape is (num_envs,)."""
        return self.command[:, self._range_idx["roll"]]

    def level_envs(self, threshold: float = 0.01) -> torch.Tensor:
        """
        The environments commanded to stay level: both pitch and roll are within
        `threshold` radians of zero.

        Args:
            threshold: The largest angle, in radians, still counted as level.

        Returns:
            Boolean tensor, shape (num_envs,)
        """
        return torch.all(torch.abs(self.command) <= threshold, dim=1)

    def when_level(
        self, threshold: float = 0.01
    ) -> Callable[[GenesisEnv], torch.Tensor]:
        """
        Returns a `when` function for reward and termination items. It is True wherever
        the command asks the robot to stay level.

        Example::

            "flat_orientation": {
                "fn": rewards.flat_orientation_l2(entity_manager=self.robot_manager),
                "weight": -5.0,
                "when": self.attitude_command.when_level(),
            },

        Args:
            threshold: The largest angle, in radians, still counted as level.
        """
        return lambda env: self.level_envs(threshold)

    def when_tilted(
        self, threshold: float = 0.01
    ) -> Callable[[GenesisEnv], torch.Tensor]:
        """
        Returns a `when` function for reward and termination items. It is True wherever
        the command asks the robot to pitch or roll.

        Args:
            threshold: The largest angle, in radians, still counted as level.
        """
        return lambda env: ~self.level_envs(threshold)

    """
    Operations
    """

    def build(self):
        """Build the debug visualizer markers"""
        super().build()
        cfg = self.visualizer_cfg
        self._commanded_arrow = self._debug.arrow(
            cfg["arrow_radius"], cfg["commanded_color"]
        )
        self._actual_arrow = self._debug.arrow(cfg["arrow_radius"], cfg["actual_color"])

    def step(self):
        """Resample the command if necessary, and draw the debug visualization"""
        if not self.enabled:
            # Otherwise the markers stay where they were last drawn
            self._debug.hide()
            return
        super().step()
        self._render_debug()

    def reset(self, env_ids: torch.Tensor | None = None):
        """
        Resample the commands of the reset environments, and redraw the debug visualization
        to match.
        """
        super().reset(env_ids)
        if not self.enabled or not self.debug_visualizer:
            return
        if env_ids is None or self._debug.envs_mask[env_ids].any():
            self._render_debug(force=True)

    def resample_command(self, env_ids: torch.Tensor):
        """Resample the command, then level the environments picked by `level_probability`."""
        super().resample_command(env_ids)
        if not self.enabled:
            return

        # torch.rand samples [0, 1), so `<` makes 0.0 never level an environment and 1.0
        # always level it
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=gs.device)
        level = torch.rand(len(env_ids), device=gs.device) < self.level_probability
        self._command[env_ids[level], :] = 0.0

    def use_gamepad(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        gamepad: Gamepad,
        pitch_axis: int | None = None,
        roll_axis: int | None = None,
    ):
        """
        Use a connected gamepad to control the command.

        Pushing the pitch stick forward tips the nose down, and pushing the roll stick
        right tips the right side down. Set an axis to `None` if that angle should not
        be controlled by the gamepad. It's then held at zero, or the closest value to
        zero within its range.

        Args:
            gamepad: The gamepad to use.
            pitch_axis: Map this gamepad axis index to the pitch.
            roll_axis: Map this gamepad axis index to the roll.

        Example::

            # Pitch on the right stick's vertical axis, and roll on its horizontal axis
            env.attitude_command.use_gamepad(gamepad, pitch_axis=3, roll_axis=2)
        """
        super().use_gamepad(
            gamepad,
            range_axis={"pitch": pitch_axis, "roll": roll_axis},
            # A stick reads -1 when pushed forward, which should be the most nose-down pitch
            invert_axis={"pitch": True},
        )

    """
    Implementation
    """

    def _render_debug(self, force: bool = False):
        """
        Draw the commanded and actual attitude arrows above each debug environment's robot.

        Args:
            force: Draw now, even if this step is not a scheduled render for the configured FPS
        """
        if not self._debug.should_draw(force):
            return

        robot = self.env.robot
        quat = robot.get_quat()
        origin = robot.get_pos().clone()
        origin[:, 2] += self.visualizer_cfg["arrow_offset"]
        length = self.visualizer_cfg["arrow_length"]

        # The base's z axis, in the world frame
        actual_up = quat_to_R(quat)[:, :, 2]
        self._actual_arrow.update(origin, actual_up * length, force=True)
        self._commanded_arrow.update(
            origin, self._commanded_up(quat) * length, force=True
        )

    def _commanded_up(self, quat: torch.Tensor) -> torch.Tensor:
        """
        The way the base's z axis would point at the commanded pitch and roll, keeping the
        robot's current yaw, in the world frame. Shape is (num_envs, 3).

        Args:
            quat: The robot's orientation, shape (num_envs, 4)
        """
        pitch, roll = self.pitch, self.roll
        yaw = quat_to_xyz(quat, rpy=True)[:, 2]
        # The z axis of the rotation pitch-then-roll (Ry @ Rx), turned by the yaw
        up_x = torch.sin(pitch) * torch.cos(roll)
        up_y = -torch.sin(roll)
        up = torch.empty((self.env.num_envs, 3), device=gs.device)
        up[:, 0] = torch.cos(yaw) * up_x - torch.sin(yaw) * up_y
        up[:, 1] = torch.sin(yaw) * up_x + torch.cos(yaw) * up_y
        up[:, 2] = torch.cos(pitch) * torch.cos(roll)
        return up
