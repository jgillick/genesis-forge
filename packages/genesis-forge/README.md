<p align="center">
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/logo_text.png" width="250" />
</p>

# Genesis Forge

Genesis Forge is a powerful robotics reinforcement learning framework using the [Genesis](https://genesis-world.readthedocs.io/en/latest/) physics simulator. It provides a flexible and modular architecture to get your robot up and running quickly with less boilerplate work.

## RL Robotics What?

Today, modern robots learn to balance, walk, and manipulate objects using [Reinforcement Learning](https://huggingface.co/learn/deep-rl-course/en/unit1/what-is-rl) algorithms. You simply create a program that defines a task and provides feedback on the robot's performance — much like training a dog with treats and commands. But with modern GPUs, you can parallelize this process across thousands of simulated robots at a time. Genesis Forge is a framework that makes this very easy to do, with [documentation](https://docs.genesisforge.io/en/latest/guide/index.html) and [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) to get you started.

## Features:

- 🦿 Action manager - Control your joints and actuators, within limits and with domain randomization
- 🏆 Reward/Termination managers - Simple and extensible reward/termination handling with automatic logging
- ↪️ Command managers - Commands your robot with debug visualization
- 🏔️ Terrain manager - Helpful terrain utilities and curriculums
- 💥 Contact manager - Comprehensive contact/collision detection and reward/termination functions
- 👊 Event manager - Randomly push your robot during training, to make it more robust
- 📈 Monitors - Log anything about your robot, including estimated motor power and torque, and use it in your rewards
- 🎬 Video Wrapper - Automatically records videos at regular intervals during training
- 🕹️ Gamepad interface - Control trained policies directly with a physical gamepad controller.
- 🤖 Deployment export - Move a trained policy to a real robot without hand-recreating the observation and action pipelines
- And more...

Learn more in the [documentation](https://docs.genesisforge.io/en/latest/)

<center>
<div>
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/cmd_locomotion.gif" alt="Massively parallel locomotion training" width="48%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/gamepad.gif" alt="Gamepad controller interface" width="48%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/terrain.gif" alt="Rough terrain" width="33%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/spider.gif" alt="Complex robots" width="33%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/cmd_pose2d.gif" alt="Obstacle avoidance" width="33%" />
</div>
</center>

## Install

Before installing Genesis Forge, ensure you have:

- Python 3.10 or newer. The exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html), and uv or pip will tell you if yours isn't supported.
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

(Optional) CUDA-compatible GPU for faster training

```shell
uv add genesis-forge
```

Or with pip:

```shell
pip install genesis-forge
```

To run a trained policy on a robot, install only the simulation-free runtime -- it
depends on numpy alone, so it fits on a Raspberry Pi or Jetson:

```shell
uv add genesis-forge-runtime
# or: pip install genesis-forge-runtime
```

See the [deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html)
for the full walkthrough.

## Example

Here's an example of a environment to teach the Go2 robot how to follow direction commands. See the full runnable example [here](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction).

```python
class Go2CEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1):
        super().__init__(num_envs=num_envs)

        # Construct the scene
        self.scene = gs.Scene(show_viewer=False)
        self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=[0.0, 0.0, 0.35],
                quat=[1.0, 0.0, 0.0, 0.0],
            ),
        )

    def config(self):
        # Robot manager - Reset the robot's initial position on reset
        self.robot_manager = EntityManager(
            self,
            entity=self.robot,
            on_reset={
                "position": {
                    "fn": reset.position(
                        position=[0.0, 0.0, 0.35],
                        quat=[1.0, 0.0, 0.0, 0.0],
                    ),
                },
            },
        )

        # Joint Actuators & Actions
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],
            default_pos={
                ".*_hip_joint": 0.0,
                ".*_thigh_joint": 0.8,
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

        # Commanded direction
        self.velocity_command = VelocityCommandManager(
            self,
            range={
                "lin_vel_x": [-1.0, 1.0],
                "lin_vel_y": [-1.0, 1.0],
                "ang_vel_z": [-1.0, 1.0],
            },
        )

        # Rewards
        RewardManager(
            self,
            cfg={
                "base_height_target": {
                    "weight": -50.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
                "tracking_lin_vel": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                "tracking_ang_vel": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_ang_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                "lin_vel_z": {
                    "weight": -1.0,
                    "fn": rewards.lin_vel_z_l2(),
                },
            },
        )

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
                    "fn": terminations.bad_orientation(limit_angle=10),  # degrees
                },
            },
        )

        # Observations
        ObservationManager(
            self,
            cfg={
                "velocity_cmd": {"fn": self.velocity_command.observation},
                "angle_velocity": {
                    "fn": lambda env: self.robot_manager.get_angular_velocity(),
                },
                "linear_velocity": {
                    "fn": lambda env: self.robot_manager.get_linear_velocity(),
                },
                "projected_gravity": {
                    "fn": lambda env: self.robot_manager.get_projected_gravity(),
                },
                "dof_position": {
                    "fn": lambda env: self.action_manager.get_dofs_position(),
                },
                "dof_velocity": {
                    "fn": lambda env: self.action_manager.get_dofs_velocity(),
                    "scale": 0.05,
                },
                "actions": {
                    "fn": observations.current_actions(),
                },
            },
        )
```

## Learn More

Check out the [user guide](https://docs.genesisforge.io/en/latest/guide/index.html) and [API reference](https://docs.genesisforge.io/en/latest/api/index.html)

## Citation

If you used Genesis Forge in your research, we would appreciate it if you could cite it.

```bibtex
@misc{Genesis-Forge,
  author = {Jeremy Gillick},
  title = {Genesis Forge: A modular reinforcement learning framework for training and deploying robot policies},
  month = {September},
  year = {2025},
  url = {https://github.com/jgillick/genesis-forge}
}
```
