import genesis as gs

from genesis_forge import ManagedEnvironment
from genesis_forge.managers import (
    ActuatorManager,
    ContactManager,
    EntityManager,
    ObservationManager,
    PositionActionManager,
    RewardManager,
    TerminationManager,
    VelocityCommandManager,
)
from genesis_forge.mdp import observations, reset, rewards, terminations

INITIAL_BODY_POSITION = (0.0, 0.0, 0.515)
INITIAL_QUAT = (1.0, 0.0, 0.0, 0.0)


class BerkeleyHumanoidEnv(ManagedEnvironment):
    """
    Example training environment for the Berkeley Humanoid robot.
    """

    def __init__(
        self,
        num_envs: int = 1,
        dt: float = 1 / 50,
        max_episode_length_s: int | None = 20,
        headless: bool = True,
    ):
        super().__init__(
            num_envs=num_envs,
            dt=dt,
            max_episode_length_sec=max_episode_length_s,
            max_episode_random_scaling=0.1,
        )

        # Construct the scene
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.5, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_self_collision=True,
                enable_joint_limit=True,
            ),
        )

        # Create terrain
        self.terrain = self.scene.add_entity(gs.morphs.Plane())

        # Robot
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(
                file="./model/berkeley_humanoid.xml",
                pos=INITIAL_BODY_POSITION,
                quat=INITIAL_QUAT,
            ),
        )

        # Camera, for headless video recording
        self.camera = self.scene.add_camera(
            pos=(2.5, 0.0, 2.5),
            lookat=(0.0, 0.0, 0.0),
            res=(1280, 720),
            fov=40,
            env_idx=0,
            debug=True,
        )
        self.camera.follow_entity(self.robot)

    def config(self):
        """
        Configure the environment managers
        """
        ##
        # Robot manager
        # i.e. what to do with the robot when it is reset
        self.robot_manager = EntityManager(
            self,
            entity=self.robot,
            on_reset={
                "position": {
                    "fn": reset.position(
                        position=INITIAL_BODY_POSITION,
                        quat=INITIAL_QUAT,
                        zero_velocity=True,
                    ),
                },
            },
        )

        ##
        # Joint Actions & actuator configuration
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],
            kp=15.0,
            kv=1.0,
            default_pos={
                "LL_HR": -0.071,
                "LR_HR": 0.071,
                "LL_HAA": 0.103,
                "LR_HAA": -0.103,
                "LL_HFE": -0.463,
                "LR_HFE": -0.463,
                "LL_KFE": 0.983,
                "LR_KFE": 0.983,
                "LL_FFE": -0.350,
                "LR_FFE": -0.350,
                "LL_FAA": 0.126,
                "LR_FAA": -0.126,
            },
            max_force={
                ".*_HR": 20.0,
                ".*_HAA": 20.0,
                ".*_HFE": 30.0,
                ".*_KFE": 30.0,
                ".*_FFE": 20.0,
                ".*_FAA": 5.0,
            },
        )
        self.action_manager = PositionActionManager(
            self,
            scale=0.5,
            use_default_offset=True,
            actuator_manager=self.actuator_manager,
        )

        ##
        # Commanded direction
        self.velocity_command = VelocityCommandManager(
            self,
            range={
                "lin_vel_x": (0.0, 1.0),
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (-0.5, 0.5),
            },
            stopped_probability=0.02,
            resample_time_sec=5.0,
            debug_visualizer=True,
            debug_visualizer_cfg={
                "envs_idx": [0],
                "arrow_offset": 0.4,
            },
        )

        ##
        # Contact managers
        self.torso_contact_manager = ContactManager(
            self,
            link_names=["torso"],
        )
        self.feet_contact_manager = ContactManager(
            self,
            link_names=[".*_faa"],
            track_air_time=True,
        )

        ##
        # Rewards
        RewardManager(
            self,
            logging_enabled=True,
            cfg={
                "command_linear_velocity": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                        entity_manager=self.robot_manager,
                    ),
                },
                "commanded_angular_velocity": {
                    "weight": 0.5,
                    "fn": rewards.command_tracking_ang_vel(
                        vel_cmd_manager=self.velocity_command,
                        entity_manager=self.robot_manager,
                    ),
                },
                "linear_velocity_penalty": {
                    "weight": -2.0,
                    "fn": rewards.lin_vel_z_l2(entity_manager=self.robot_manager),
                },
                "angular_velocity_penalty": {
                    "weight": -0.05,
                    "fn": rewards.ang_vel_xy_l2(entity_manager=self.robot_manager),
                },
                "action_rate": {
                    "weight": -0.01,
                    "fn": rewards.action_rate_l2(),
                },
                "feet_air_time": {
                    "weight": 0.5,
                    "fn": rewards.feet_air_time(
                        time_threshold=0.2,
                        time_threshold_max=0.5,
                        contact_manager=self.feet_contact_manager,
                    ),
                    "when": self.velocity_command.when_moving(threshold=0.1),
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
                # Terminate if the robot's body hits the ground
                "torso_contact": {
                    "fn": terminations.contact_force(
                        contact_manager=self.torso_contact_manager,
                    ),
                },
            },
        )

        ##
        # Observations
        ObservationManager(
            self,
            cfg={
                "velocity_cmd": {
                    "fn": observations.command(command_manager=self.velocity_command)
                },
                "angle_velocity": {
                    "fn": observations.entity_angular_velocity(
                        entity_manager=self.robot_manager
                    ),
                },
                "linear_velocity": {
                    "fn": observations.entity_linear_velocity(
                        entity_manager=self.robot_manager
                    ),
                },
                "projected_gravity": {
                    "fn": observations.entity_projected_gravity(
                        entity_manager=self.robot_manager
                    ),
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
