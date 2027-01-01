# Genesis Forge

<img src="media/logo_text.png" alt="Genesis Forge" width="300px" style="display:block;margin:0 auto">

<br />

Genesis Forge is an open-source reinforcement learning framework for robotics, built on the [Genesis](https://genesis-world.readthedocs.io/en/latest/) physics simulator. It's simple, modular, runs on any computer, and is built to be the fastest path from simulation to a real robot.

## RL robotics, what?

Today, modern robots learn to balance, walk, and manipulate objects using [Reinforcement Learning](https://huggingface.co/learn/deep-rl-course/en/unit1/what-is-rl) algorithms. You create a program that defines a task and gives feedback on the robot's performance, much like training a dog with treats and commands. With a modern computer, you can run this across thousands of simulated robots at a time. Genesis Forge is a framework that makes this easy to do, with [documentation](guide/quick_start.md) and [examples](guide/examples.md) to get you started.

## Where to start

- 👋 **New to this?** Run the [Quick Start](guide/quick_start.md), then work through the [Examples](guide/examples.md) one at a time. [How It Works](guide/index.md) explains the terms along the way.
- 🖥️ **Rather not write code?** Train [your first robot in the studio](studio/first_robot.md), an app for building and training environments.
- 📦 **Building an environment?** Start with [Building an Environment](guide/environment.md) and [Training and Evaluating](guide/training.md), then look up each [manager](guide/managers/index.md).
- 🤖 **Have a robot?** Read [Sim to Real](guide/sim_to_real.md), then [Deploy to Robot](guide/deployment.md).
- 🔁 **Used Isaac Lab?** [Coming from Isaac Lab](guide/isaac_lab.md) shows where everything moved.

## Key features

- 🖥️ [Studio](studio/index.md) - An app to build, train and watch your environments, without writing code
- 🦿 [Action managers](guide/managers/action.md) - Control your joints and actuators, within limits and with domain randomization
- 🏆 [Reward](guide/managers/reward.md)/[Termination](guide/managers/termination.md) managers - Simple and extensible reward/termination handling with automatic logging
- ↪️ [Command managers](guide/managers/command.md) - Command your robot, with debug visualization
- 🏔️ [Terrain manager](guide/managers/terrain.md) - Helpful terrain utilities and curriculums
- 💥 [Contact manager](guide/managers/contact.md) - Comprehensive contact/collision detection and reward/termination functions
- 👊 [Event manager](guide/managers/event.md) - Randomly push your robot during training, to make it more robust
- 📈 [Monitors](guide/managers/monitor.md) - Log anything about your robot, including estimated motor power and torque, and use it in your rewards
- 🎬 [Video wrapper](guide/recording.md) - Automatically records videos at regular intervals during training
- 🕹️ [Gamepad interface](guide/gamepad.md) - Control trained policies directly with a physical gamepad controller
- 🤖 [Deployment export](guide/deployment.md) - Move a trained policy to a real robot without hand-recreating the observation and action pipelines
- Works with [RSL-RL](https://github.com/leggedrobotics/rsl_rl/tree/main) and [skrl](https://skrl.readthedocs.io/en/latest/)

<video autoplay="" muted="" loop="" playsinline="" controls="" src="media/cmd_locomotion.webm"></video>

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
