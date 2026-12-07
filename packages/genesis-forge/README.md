<p align="center">
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/logo_text.png" width="250" />
</p>

# Genesis Forge

Genesis Forge is an open-source reinforcement learning framework for robotics, built on the [Genesis](https://genesis-world.readthedocs.io/en/latest/) physics simulator. It's simple, modular, runs on any computer, and is built to be the fastest path from simulation to a real robot.

👋 **[Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html)** &nbsp;·&nbsp; 📖 **[Documentation](https://docs.genesisforge.io/en/latest/guide/index.html)** &nbsp;·&nbsp; 🤖 **[Examples](https://github.com/jgillick/genesis-forge/tree/main/examples)** &nbsp;·&nbsp; 🚀 **[Deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html)**

<center>
<div>
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/cmd_locomotion.gif" alt="Massively parallel locomotion training" width="48%" />
<img src="https://raw.githubusercontent.com/jgillick/genesis-forge/main/docs/media/gamepad.gif" alt="Gamepad controller interface" width="48%" />
</div>
</center>

## Install

We recommend [uv](https://docs.astral.sh/uv/):

```shell
uv add genesis-forge
```

Or with pip:

```shell
pip install genesis-forge
```

You'll need Python 3.10 or newer. The exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html), and uv or pip will tell you if yours isn't supported. No NVIDIA GPU is required.

To run a trained policy on your robot, install [genesis-forge-runtime](https://pypi.org/project/genesis-forge-runtime/) there instead. It only needs numpy.

## How it works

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

When training finishes, one call exports your trained policy and its observation and action processing into a single bundle for your robot:

```python
export(env, "trained.gfb", policy_path="policy.onnx")
```

## Try it out

The quickest way to see it work is to run an example. This one teaches the Go2 robot to walk forward:

```shell
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge/examples/basic
uv run ./train.py
uv run ./eval.py
```

The [Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html) walks through what's happening, and how to make it your own.

## Learn more

- 👋 New to this? Start with the [Quick Start](https://docs.genesisforge.io/en/latest/guide/quick_start.html), then work through the [examples](https://github.com/jgillick/genesis-forge/tree/main/examples) in order.
- 📦 Want the details? Each manager has its own page in the [user guide](https://docs.genesisforge.io/en/latest/guide/managers/index.html), and there's a full [API reference](https://docs.genesisforge.io/en/latest/api/index.html).
- 🤖 Have a robot? Read the [deployment guide](https://docs.genesisforge.io/en/latest/guide/deployment.html).
- 💬 Questions or ideas? [Open an issue](https://github.com/jgillick/genesis-forge/issues). I'd love to hear what you're building.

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

## License

Apache-2.0. See [LICENSE](https://github.com/jgillick/genesis-forge/blob/main/LICENSE).
