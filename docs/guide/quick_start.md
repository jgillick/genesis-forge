# 👋 Quick Start

This guide will help you create your first robotic RL environment with Genesis Forge and train an agent in just a few minutes.

## Installation

First, install Genesis Forge and its dependencies:

```bash
pip install genesis-forge
```

For training, you'll also need an RL library. We recommend RSL-RL:

```bash
pip install tensorboard "rsl-rl-lib~=5.0"
```

## Genesis Simulator

This framework is built around the [Genesis Simulator](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/what_is_genesis.html). If you're new to Genesis, we recommend starting with the [Hello, Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/getting_started/hello_genesis.html) guide to get familiar with the fundamentals.

## Your First Environment

Let's create a simple locomotion environment where a quadruped robot learns to walk forward. Here's a complete environment:

```python title="my_first_env.py"

""" A simple Go2 robot locomotion environment"""

import torch
import genesis as gs
from genesis_forge import ManagedEnvironment
from genesis_forge.managers import (
    RewardManager,
    TerminationManager,
    EntityManager,
    ObservationManager,
    ActuatorManager,
    PositionActionManager,
)
from genesis_forge.mdp import reset, rewards, terminations, observations


class MyFirstEnv(ManagedEnvironment):
    def __init__(
        self,
        num_envs: int = 1,
        dt: float = 1/50,  # 50Hz control frequency
        max_episode_length_s: int = 20,
        headless: bool = True,
    ):
        super().__init__(
            num_envs=num_envs,
            dt=dt,
            max_episode_length_sec=max_episode_length_s,
        )

        # Build the simulation scene
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf", # this is loaded from the genesis lib
                pos=[0.0, 0.0, 0.4],
                quat=[1.0, 0.0, 0.0, 0.0],
            ),
        )

        # Camera for recording videos during training
        self.camera = self.scene.add_camera(
            pos=(-2.5, -1.5, 1.0),
            lookat=(0.0, 0.0, 0.0),
            res=(1280, 720),
            fov=40,
            env_idx=0,
        )

    def config(self):
        """Configure managers"""

        # Set target velocity (forward at 0.5 m/s)
        self.target_vel = torch.zeros((self.num_envs, 3), device=gs.device)
        self.target_vel[:, 0] = 0.5  # X-axis velocity

        # Entity Manager - Handles robot resets
        self.robot_manager = EntityManager(
            self,
            entity=self.robot,
            on_reset={
                "position": {
                    "fn": reset.position(
                        position=[0.0, 0.0, 0.4],
                        quat=[1.0, 0.0, 0.0, 0.0],
                    ),
                },
            },
        )

        # Actuator/Action Managers - Maps step actions to joint positions
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],  # Control all joints
            default_pos={
                ".*_hip_joint": 0.0,
                "FL_thigh_joint": 0.8,
                "FR_thigh_joint": 0.8,
                "RL_thigh_joint": 1.0,
                "RR_thigh_joint": 1.0,
                ".*_calf_joint": -1.5,
            },
            kp=20, # PD controller positional gains
            kv=0.5, # PD controller velocity gains
        )
        self.action_manager = PositionActionManager(
            self,
            scale=0.25,  # Scale actions
            use_default_offset=True, # DOF actions are relative to the default_pos positions
            actuator_manager=self.actuator_manager,
        )

        # Reward Manager - Defines what behaviors to encourage
        RewardManager(
            self,
            cfg={
                # Maintain target height
                "base_height": {
                    "weight": -50.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
                # Track forward velocity
                "velocity_tracking": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        command=self.target_vel[:, :2],
                    ),
                },
                # Minimize vertical motion
                "vertical_velocity": {
                    "weight": -1.0,
                    "fn": rewards.lin_vel_z_l2(),
                },
                # Encourage smooth actions
                "action_smoothness": {
                    "weight": -0.005,
                    "fn": rewards.action_rate_l2(),
                },
            },
        )

        # Termination Manager - Defines when episodes end
        self.termination_manager = TerminationManager(
            self,
            logging_enabled=True,
            term_cfg={
                # Episode should end (timeout) when it hits the max episode length
                "timeout": {
                    "fn": terminations.timeout(),
                    "time_out": True,
                },
                # Terminate if the robot is falling over
                "fall_over": {
                    "fn": terminations.bad_orientation(limit_angle=10),  # degrees
                },
            },
        )

        # Observation Manager - Defines what the agent observes
        ObservationManager(
            self,
            cfg={
                "angular_velocity": {
                    "fn": lambda env: self.robot_manager.get_angular_velocity(),
                    "scale": 0.25,
                },
                "linear_velocity": {
                    "fn": lambda env: self.robot_manager.get_linear_velocity(),
                    "scale": 2.0,
                },
                "projected_gravity": {
                    "fn": lambda env: self.robot_manager.get_projected_gravity(),
                },
                "joint_positions": {
                    "fn": lambda env: self.action_manager.get_dofs_position(),
                },
                "joint_velocities": {
                    "fn": lambda env: self.action_manager.get_dofs_velocity(),
                    "scale": 0.05,
                },
                "actions": {
                    "fn": observations.current_actions(),
                },
            },
        )
```

## Training Your Agent

Now let's train a policy using RSL-RL:

```python title="train.py"

import copy
import os
import pickle

import genesis as gs
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper
from rsl_rl.runners import OnPolicyRunner
from my_first_env import MyFirstEnv

LOG_DIR = "./logs/my_first_robot"

# Initialize Genesis
gs.init(backend=gs.gpu)  # Use gs.cpu if no GPU available

# Create environment with 4096 parallel simulations
env = MyFirstEnv(num_envs=4096, headless=True)

# Add video recording during training (optional)
env = VideoWrapper(
    env,
    video_length_sec=10,
    out_dir=f"{LOG_DIR}/videos",
    episode_trigger=lambda ep: ep % 2 == 0,  # Record every 2nd episode
)

# Wrap for RSL-RL compatibility
env = RslRlWrapper(env)
env.build()
env.reset()

# PPO training configuration
train_cfg = {
    "algorithm": {
        "class_name": "PPO",
        "clip_param": 0.2,
        "desired_kl": 0.01,
        "entropy_coef": 0.01,
        "gamma": 0.99,
        "lam": 0.95,
        "learning_rate": 0.001,
        "max_grad_norm": 1.0,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "schedule": "adaptive",
        "use_clipped_value_loss": True,
        "value_loss_coef": 1.0,
        "rnd_cfg": None,
        "symmetry_cfg": None,
    },
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
        },
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
    },
    "seed": 42,
    "num_steps_per_env": 24,
    "save_interval": 100,
    "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
}

# Save the config, so the eval script can load the same one
os.makedirs(LOG_DIR, exist_ok=True)
with open(f"{LOG_DIR}/cfgs.pkl", "wb") as f:
    pickle.dump([train_cfg], f)

# Train the agent
runner = OnPolicyRunner(env, copy.deepcopy(train_cfg), LOG_DIR, device=gs.device)
runner.learn(num_learning_iterations=300)

print(f"Training complete! Check {LOG_DIR} for the results and video recordings.")
```

Run the training with:

```bash
python train.py
```

## Evaluating Your Trained Policy

After training, you can visualize your trained policy:

```python title="eval.py"

import glob
import pickle

import torch
import genesis as gs
from genesis_forge.wrappers import RslRlWrapper
from rsl_rl.runners import OnPolicyRunner
from my_first_env import MyFirstEnv

LOG_DIR = "./logs/my_first_robot"

# Initialize Genesis with visualization
gs.init(backend=gs.gpu)

# Create a single environment with visualization
env = MyFirstEnv(num_envs=1, headless=False)
env = RslRlWrapper(env)
env.build()
env.reset()

# Load the training config and the last saved model
with open(f"{LOG_DIR}/cfgs.pkl", "rb") as f:
    [train_cfg] = pickle.load(f)
models = glob.glob(f"{LOG_DIR}/model_*.pt")
last_model = max(models, key=lambda path: int(path.split("_")[-1].split(".")[0]))

# Load the trained policy
runner = OnPolicyRunner(env, train_cfg, LOG_DIR, device=gs.device)
runner.load(last_model)
policy = runner.get_inference_policy(device=gs.device)

# Run the policy
obs, _ = env.reset()
with torch.no_grad():
    while True:
        actions = policy(obs)
        obs, _, _, _ = env.step(actions)
```

## Other examples

Explore the complete examples in the repository:

- **[Simple Locomotion](https://github.com/jgillick/genesis-forge/tree/main/examples/basic)**: Basic forward walking
- **[Commanded direction](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction)**: Follow velocity commands
- **[Rough Terrain](https://github.com/jgillick/genesis-forge/tree/main/examples/rough_terrain)**: Navigate challenging terrain
- **[Terrain Curriculum](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum)**: Work up to rougher terrain as the robot improves

## Troubleshooting

### GPU Memory Issues

If you run out of GPU memory, reduce the number of parallel environments:

```python
env = MyFirstEnv(num_envs=1024)  # Instead of 4096
```

### Poor Policy Performance

- Increase training iterations
- Tune reward weights
- Add curriculum learning for complex tasks
- Check that observations are properly scaled

## Next Steps

- Learn about the [Gamepad controller integration](gamepad.md) to drive your trained policy
- Browse the [API Documentation](../api/index.md) for detailed reference
- Join our [Discord community](https://discord.gg/genesis-forge) for help and discussions

Happy training! 🚀
