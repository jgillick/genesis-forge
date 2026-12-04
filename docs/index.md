# Genesis Forge

<img src="media/logo_text.png" alt="Genesis Forge" width="300px" style="display:block;margin:0 auto">

<br />

Genesis Forge is a powerful robotics reinforcement learning framework using the [Genesis](https://genesis-world.readthedocs.io/en/latest/) physics simulator. It provides a flexible and modular architecture to get your robot up and running quickly with less boilerplate work.

## RL Robotics, What?

Today, modern robots learn to balance, walk, manipulate objects, and more, using AI/[Reinforcement Learning](https://huggingface.co/learn/deep-rl-course/en/unit1/what-is-rl) algorithms. You simply create a program that defines a task and provides feedback on the robot's performance — much like training a dog with treats and commands. Genesis Forge is a framework that makes this very easy to, with [documentation](https://docs.genesisforge.io/en/latest/guide/index.html) and [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) to get you started.

## Where to start

- 👋 **New to this?** Run the [Quick Start](guide/quick_start.md), then work through the [Examples](guide/examples.md) one at a time. [How It Works](guide/concepts.md) explains the terms along the way.
- 📦 **Building an environment?** Start with the [Overview](guide/index.md), then look up each [manager](guide/managers/index.md).
- 🤖 **Have a robot?** Read [Deploy to Robot](guide/deployment.md).

## Key Features

- ⚙️ Modular composable environment design
- 💥 Comprehensive contact/collision manager
- 🎬 Automatically record video snippets during training
- 🕹️ Connect a game controller for hands-on policy evaluation and play-mode.
- 🤖 Seamless integration with popular RL libraries: [RSL-RL](https://github.com/leggedrobotics/rsl_rl/tree/main) and [SKRL](https://skrl.readthedocs.io/en/latest/)

<video autoplay="" muted="" loop="" playsinline="" controls="" src="media/cmd_locomotion.webm"></video>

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
