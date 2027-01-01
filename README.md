<p align="center">
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/logo_text.png" width="250" />
</p>

# Genesis Forge

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24887924.svg)](https://doi.org/10.5281/zenodo.24887924)

Genesis Forge is an open-source reinforcement learning framework for robotics, built on the [Genesis](https://genesis-world.readthedocs.io/en/latest/) physics simulator. It's simple, modular, runs on any computer, and is built to be the fastest path from simulation to a real robot.

👋 **[Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html)** &nbsp;·&nbsp; 📖 **[Documentation](https://docs.genesisforge.io/en/latest/guide/index.html)** &nbsp;·&nbsp; 🤖 **[Examples](https://github.com/jgillick/genesis-forge/tree/main/examples)** &nbsp;·&nbsp; 🚀 **[Deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html)**

<center>
<div>
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/cmd_locomotion.gif" alt="Massively parallel locomotion training" width="48%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/gamepad.gif" alt="Gamepad controller interface" width="48%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/terrain.gif" alt="Rough terrain" width="33%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/spider.gif" alt="Complex robots" width="33%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/cmd_pose2d.gif" alt="Obstacle avoidance" width="33%" />
</div>
</center>

## Genesis Forge Studio

Build your environment, train it, and watch your robot learn, all in one app and without writing code. When you'd rather work in Python, export it as a regular Genesis Forge project.

<a href="https://docs.genesisforge.io/en/latest/studio/index.html"><img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/studio/builder.jpg" alt="The studio's builder, with the Go2 robot" width="100%" /></a>

👋 **[Train your first robot in the studio](https://docs.genesisforge.io/en/latest/studio/first_robot.html)** &nbsp;·&nbsp; 📖 **[Learn about the studio](https://docs.genesisforge.io/en/latest/studio/index.html)**

## RL Robotics What?

Today, modern robots learn to balance, walk, and manipulate objects using [Reinforcement Learning](https://huggingface.co/learn/deep-rl-course/en/unit1/what-is-rl) algorithms. You create a program that defines a task and gives feedback on the robot's performance, much like training a dog with treats and commands. With a modern computer, you can run this across thousands of simulated robots at a time. Genesis Forge is a framework that makes this easy to do, with [documentation](https://docs.genesisforge.io/en/latest/guide/index.html) and [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) to get you started.

## How it works

### 1. Describe the task

Your environment is mostly configuration. Each manager handles one part of the training program: rewards, observations, actions, commands, and so on.

```python
class MyRobotEnv(ManagedEnvironment):
    def config(self):
        # ...

        RewardManager(
            self,
            cfg={
                # Follow the commanded direction
                "tracking_lin_vel": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                # Stay at the target height
                "base_height": {
                    "weight": -50.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
            },
        )
```

You can see the full environment in the [command direction example](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction).

### 2. Train

Train with [RSL-RL](https://github.com/leggedrobotics/rsl_rl) or [skrl](https://skrl.readthedocs.io/en/latest/). Genesis Forge logs every reward and termination to tensorboard and records videos as it goes.

### 3. Deploy to your robot

When training finishes, one call exports your trained policy and its observation and action processing into a single portable bundle:

```python
export(env, "trained.gfb", policy_path="policy.onnx")
```

Your robot only needs the bundle and `genesis-forge-runtime`, a numpy-only package light enough for a Raspberry Pi:

```python
from genesis_forge_runtime import load_bundle

bundle = load_bundle("trained.gfb")
observation_assembler = bundle.create_observation_assembler()
action_processor = bundle.create_action_processor()

while True:
    observation = observation_assembler.assemble({...})  # <~ your sensor readings
    actions = policy(observation)  # <~ send observations to your policy and get actions
    targets = action_processor.process(actions)
    send_to_motors(targets.by_joint)
```

See the [deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html) for the full walkthrough.

## Try it out

Don't want to write code? [Start in the studio](https://docs.genesisforge.io/en/latest/studio/first_robot.html) instead.

The quickest way to see it work is to run an example. This one teaches the Go2 robot to walk forward, and uses [uv](https://docs.astral.sh/uv/) (pip is also supported, see the [README](https://github.com/jgillick/genesis-forge/tree/main/examples/basic/README.md)):

```shell
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge/examples/basic
uv run ./train.py
```

Then watch the trained policy:

```shell
uv run ./eval.py
```

No NVIDIA GPU is required. If you don't have a GPU at all, add `-d cpu` to both commands.

From there, the [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) build on each other: commanded directions, contact sensors, domain randomization, rough terrain, and more. Two of them run on real robots:

- 🚗 [Wheeled robot](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) - trained in simulation, then deployed to a four-wheeled car with a Raspberry Pi
- ⚖️ [Puck](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance) - an open-source robot that balances on two wheels

## Features

- 🖥️ [Studio](https://docs.genesisforge.io/en/latest/studio/index.html) - An app to build, train and watch your environments, without writing code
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

## Install

This repository publishes three packages.

| Package                                                       | Install on            | What it does                                                                                                |
| ------------------------------------------------------------- | --------------------- | ----------------------------------------------------------------------------------------------------------- |
| **[genesis-forge](./packages/genesis-forge)**                 | your training machine | The framework: managers, MDP functions, environments, and the deployment exporter. Needs Genesis and torch. |
| **[genesis-forge-runtime](./packages/genesis-forge-runtime)** | the robot             | Replays the trained observation and action pipelines with **numpy only**. No simulator, no torch.           |
| **[genesis-forge-studio](./packages/genesis-forge-studio)**   | your training machine | An app to build, train and watch environments without writing code.                                         |

The studio has [its own installer](https://docs.genesisforge.io/en/latest/studio/guide.html#install-and-start), which doesn't need Python. For the other two, we recommend [uv](https://docs.astral.sh/uv/):

```bash
uv add genesis-forge            # to train
uv add genesis-forge-runtime    # deploy on the robot
```

Or with pip:

```bash
pip install genesis-forge            # to train
pip install genesis-forge-runtime    # deploy on the robot
```

## Learn more

- 👋 New to this? Start with the [Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html), then work through the [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) in order.
- 📦 Want the details? Each manager has its own page in the [user guide](https://docs.genesisforge.io/en/latest/guide/managers/index.html), and there's a full [API reference](https://docs.genesisforge.io/en/latest/api/index.html).
- 🤖 Have a robot? Read the [deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html) and the [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot).
- 💬 Questions or ideas? [Open an issue](https://github.com/jgillick/genesis-forge/issues). I'd love to hear what you're building.

## Citation

If you used Genesis Forge in your research, we would appreciate it if you could cite it.

```bibtex
@misc{Genesis-Forge,
  author = {Jeremy Gillick},
  title = {Genesis Forge: A modular reinforcement learning framework for training and deploying robot policies},
  month = {September},
  year = {2025},
  url = {https://github.com/jgillick/genesis-forge},
  doi = {10.5281/zenodo.24887924}
}
```

## License

Apache-2.0. See [LICENSE](./LICENSE).
