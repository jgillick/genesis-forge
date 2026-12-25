import genesis as gs
import torch
from gait_command_manager import GaitCommandManager

from genesis_forge import ManagedEnvironment
from genesis_forge.managers import (
    ActuatorManager,
    ContactManager,
    CurriculumManager,
    EventManager,
    ObservationManager,
    PositionActionManager,
    RewardManager,
    TerminationManager,
    VelocityCommandManager,
)
from genesis_forge.mdp import curriculum, observations, reset, rewards, terminations


class Go2GaitTrainingEnv(ManagedEnvironment):
    """
    Example training environment for the Go2 robot.
    """

    def __init__(
        self,
        num_envs: int = 1,
        dt: float = 1 / 50,  # control frequency on real robot is 50hz
        max_episode_length_s: int | None = 20,
        headless: bool = True,
        gamepad_control: bool = False,
        steps_per_iteration: int | None = None,
    ):
        super().__init__(
            num_envs=num_envs,
            dt=dt,
            max_episode_length_sec=max_episode_length_s,
            max_episode_random_scaling=0.4,
            steps_per_iteration=steps_per_iteration,
        )
        self._gamepad_control = gamepad_control

        # Construct the scene
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
                max_collision_pairs=60,
            ),
        )

        # Create terrain
        self.terrain = self.scene.add_entity(gs.morphs.Plane())

        # Robot
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=(0.0, 0.0, 0.4),
                quat=(1.0, 0.0, 0.0, 0.0),
                links_to_keep=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
            ),
        )

        # Camera, for headless video recording
        self.camera = self.scene.add_camera(
            pos=(2.5, 1.5, 1.0),
            lookat=(0.0, 0.0, 0.0),
            res=(1280, 720),
            fov=40,
            env_idx=0,
            debug=True,
            GUI=self._gamepad_control,
        )
        self.camera.follow_entity(self.robot)

    def config(self):
        """
        Configure the environment managers
        """
        ##
        # Events
        # i.e. what happens to the robot at the start of an episode
        self.event_manager = EventManager(
            self,
            on_reset={
                # Reset the robot's initial position
                "position": {
                    "fn": reset.position(),
                },
            },
        )

        ##
        # Joint Actuators/Actions
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[
                "FL_.*_joint",
                "FR_.*_joint",
                "RL_.*_joint",
                "RR_.*_joint",
            ],
            default_pos={
                ".*_hip_joint": 0.0,
                "FL_thigh_joint": 0.8,
                "FR_thigh_joint": 0.8,
                "RL_thigh_joint": 1.0,
                "RR_thigh_joint": 1.0,
                ".*_calf_joint": -1.5,
            },
            kp=20,
            kv=0.5,
        )
        self.action_manager = PositionActionManager(
            self,
            scale=0.25,
            use_default_offset=True,
            actuator_manager=self.actuator_manager,
        )

        ##
        # Contact manager
        self.foot_contact_manager = ContactManager(
            self,
            link_names=[".*_foot"],
            air_time_contact_threshold=1.0,
        )
        self.body_contact_manager = ContactManager(
            self,
            link_names=["base"],
            air_time_contact_threshold=1.0,
        )
        self.bad_contact_manager = ContactManager(
            self,
            link_names=[".*_thigh", ".*_calf"],
        )

        ##
        # Commanded direction
        self.velocity_command = VelocityCommandManager(
            self,
            range={
                "lin_vel_x": (-1.0, 1.0),
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (-1.0, 1.0),
            },
            stopped_probability=0.00,
            resample_time_sec=3.0,
        )

        ##
        # Gait command manager
        self.gait_command_manager = GaitCommandManager(
            self,
            foot_names={
                "FL": "FL_foot",
                "FR": "FR_foot",
                "RL": "RL_foot",
                "RR": "RR_foot",
            },
            resample_time_sec=4.0,
        )

        ##
        # Rewards
        self.reward_manager = RewardManager(
            self,
            logging_enabled=True,
            cfg={
                # Reward for maintaining the correct gait phase
                "gait_phase_reward": {
                    "weight": 1.5,
                    "fn": self.gait_command_manager.gait_phase_reward,
                    "params": {
                        "contact_manager": self.foot_contact_manager,
                    },
                },
                # Gait reward for keeping feet at the correct height
                "foot_height_reward": {
                    "weight": 0.9,
                    "fn": self.gait_command_manager.foot_height_reward,
                },
                # Penalize the robot walking on it's legs instead of its feet
                "bad_contact": {
                    "weight": -1.0,
                    "fn": rewards.contact_force(
                        contact_manager=self.bad_contact_manager,
                    ),
                },
                # Make sure the robot stays standing at a reasonable height (0.3 meters)
                "height_target": {
                    "weight": -25.0,
                    "fn": rewards.base_height(target_height=0.35),
                },
                # Encourage the robot to follow the commanded linear velocity
                "command_linear_velocity": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                # Encourage the robot to follow the commanded angular velocity
                "commanded_angular_velocity": {
                    "weight": 0.5,
                    "fn": rewards.command_tracking_ang_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                # Penalizes actions that change back-and-forth a lot
                # which discourages the robot from making jittery actuator movements
                "action_rate": {
                    "weight": -0.01,
                    "fn": rewards.action_rate_l2(),
                },
                # Discourage abrupt joint velocity changes (e.g. jerky joint movements)
                "dof_acceleration": {
                    "weight": -5.0e-7,
                    "fn": rewards.dof_acc_l2(
                        actuator_manager=self.actuator_manager,
                    ),
                },
            },
        )

        ##
        # Termination conditions
        self.termination_manager = TerminationManager(
            self,
            logging_enabled=True,
            term_cfg={
                # The episode ended
                "timeout": {
                    "fn": terminations.timeout(),
                    "time_out": True,
                },
                # Terminate if the robot's pitch and yaw angles are too large
                "fall_over": {
                    "fn": terminations.bad_orientation(
                        limit_angle=20.0,
                    ),
                },
                # Terminate if the body falls over
                "body_contact": {
                    "fn": terminations.contact_force(
                        contact_manager=self.body_contact_manager,
                        threshold=1.0,
                    ),
                },
            },
        )

        ##
        # Observations
        ObservationManager(
            self,
            name="policy",
            history_len=5,
            cfg={
                "gait_command": {
                    "fn": self.gait_command_manager.observation,
                },
                "velocity_cmd": {
                    "fn": self.velocity_command.observation,
                },
                "angle_velocity": {
                    "fn": observations.entity_angular_velocity(),
                },
                "linear_velocity": {
                    "fn": observations.entity_linear_velocity(),
                },
                "projected_gravity": {
                    "fn": observations.entity_projected_gravity(),
                },
                "dof_position": {
                    "fn": observations.entity_dofs_position(
                        action_manager=self.action_manager
                    ),
                },
                "dof_velocity": {
                    "fn": observations.entity_dofs_velocity(
                        action_manager=self.action_manager
                    ),
                    "scale": 0.05,
                },
                "actions": {
                    "fn": observations.current_actions(),
                },
            },
        )
        # Priviledged observations for the "critic" policy
        # The "policy" observations will also be included with these observations by rsl_rl via the obs_groups config.
        # You can keep the observation groups entirely separate by setting obs_groups to {"policy": ["policy"], "critic": ["critic"]}
        ObservationManager(
            self,
            name="critic",
            history_len=5,
            cfg={
                "foot_contact_force": {
                    "fn": observations.contact_force(
                        contact_manager=self.foot_contact_manager,
                    ),
                },
                "dof_force": {
                    "fn": observations.entity_dofs_force(
                        actuator_manager=self.actuator_manager,
                    ),
                    "scale": 0.1,
                },
            },
        )

        ##
        # Curriculum
        # Start with one gait, and add the next once the robot has learned the ones it has
        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                # Add a gait, and widen the gait period range, when the gait phase reward
                # is over 0.75
                "gaits": {
                    "when": curriculum.reward_at_least(
                        reward="gait_phase_reward", threshold=0.75
                    ),
                    "fn": self.gait_command_manager.add_gait,
                    # Give the robot a few iterations with the new gait before checking again
                    "cooldown_iterations": 4,
                },
                "gait_period": {
                    "when": curriculum.reward_at_least(
                        reward="gait_phase_reward", threshold=0.75
                    ),
                    "fn": self.gait_command_manager.widen_gait_period_range,
                    "cooldown_iterations": 4,
                },
                # Widen the foot clearance range when the foot height reward is over 0.8
                "foot_clearance": {
                    "when": curriculum.reward_at_least(
                        reward="foot_height_reward", threshold=0.8
                    ),
                    "fn": self.gait_command_manager.widen_foot_clearance_range,
                    "cooldown_iterations": 4,
                },
            },
        )

    def step(self, actions: torch.Tensor):
        # Render the camera if not headless
        if self._gamepad_control:
            self.camera.render()
        return super().step(actions)
