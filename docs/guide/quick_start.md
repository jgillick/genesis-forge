# 👋 Quick Start

In this guide you'll train a Go2 robot dog to walk forward, watch the result, and then change the environment to make it your own.

You'll need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). You don't need an NVIDIA GPU, and you don't need to know reinforcement learning yet. If you've trained RL agents before, skip ahead to [How the environment works](#how-the-environment-works).

!!! tip "Rather not write code?"

    [Your First Robot in the Studio](../studio/first_robot.md) trains the same robot in an app, with nothing to clone or set up.

## Run the example

Let's start by running a working example. Clone the repo and train the [basic example](https://github.com/jgillick/genesis-forge/tree/main/examples/basic):

```bash
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge/examples/basic
uv run ./train.py
```

(pip is also supported, see the example's [README](https://github.com/jgillick/genesis-forge/tree/main/examples/basic/README.md))

This simulates 4096 robots at the same time, for 155 training iterations. For reference, it takes about five minutes on my Mac.

While it trains, you'll see a status report like this for each iteration:

```
                           Learning iteration 154/155

                            Total steps: 15237120
                       Steps per second: 65661
                        Collection time: 1.055s
                          Learning time: 0.442s
                        Mean value loss: 0.0000
                    Mean surrogate loss: -0.0020
                      Mean entropy loss: 0.1627
                            Mean reward: 19.57
                    Mean episode length: 1051.94
                        Mean action std: 0.24
                 Terminations / timeout: 0.0002
                Rewards / height_target: -0.0027
       Rewards / target_linear_velocity: 0.9911
      Rewards / linear_velocity_penalty: -0.0066
     Rewards / angular_velocity_penalty: -0.0068
                  Rewards / action_rate: -0.0307
--------------------------------------------------------------------------------
                         Iteration time: 1.50s
                           Time elapsed: 0:05:00
                                    ETA: 0:00:00
```

This is the last iteration of my run. The line to watch is `Mean reward`. This is the robot's total score for an episode, from all of your rewards, averaged across the robots. A higher number means it's doing more of what you asked for. Mine started at -0.41 and ended at 19.57, as the robots figured out what I wanted from them.

If you run out of memory, train with fewer robots. If you don't have a GPU at all, train on the CPU:

```bash
uv run ./train.py -n 1024   # fewer robots
uv run ./train.py -d cpu    # no GPU
```

## Watch it learn

The training program records a video every couple of episodes, and saves them to `./logs/go2-basic/videos`. You can watch the robot's walking improve from one video to the next.

To see the numbers behind it, open tensorboard in another terminal:

```bash
uv run tensorboard --logdir ./logs/
```

Start with the "Train" section. `mean_reward` shows the robots' score climbing over the whole run. `mean_episode_length` is how long they last before an episode ends, so it jumps up once they stop falling over.

<figure markdown="span">
  ![The Train section in tensorboard](../media/quickstart_tensorboard_train.webp)
  <figcaption>The "Train" section at the end of training</figcaption>
</figure>

Every reward and termination in the environment also gets its own chart. Two good ones to look at next:

- `Rewards / target_linear_velocity` goes up as the robot gets better at walking at the target speed.
- `Terminations / fall_over` drops to zero as it stops falling over.

## See the result

Once training is done, open the trained policy in the viewer:

```bash
uv run ./eval.py
```

You should see the robot walking forward, like this:

<video autoplay="" muted="" loop="" playsinline="" src="../media/quickstart_normal.webm" style="width: 100%; max-width: 480px;"></video>

## How the environment works

Everything the robot learned came from one file, `environment.py`. It builds the simulated scene, and then `config()` sets up a handful of managers. Each manager handles one part of the training program:

| Manager                                       | What it does here                                                                                          |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| [EventManager](managers/event.md)             | Puts the robot back at its starting position when an episode ends                                          |
| [ActuatorManager](managers/actuator.md)       | Sets up the leg joints: their gains and default standing pose                                              |
| [PositionActionManager](managers/action.md)   | Turns the policy's output into a target position for each joint                                            |
| [RewardManager](managers/reward.md)           | Scores the robot on every step. This is how you tell it what you want                                      |
| [TerminationManager](managers/termination.md) | Ends the episode when time runs out, or the robot falls over                                               |
| [ObservationManager](managers/observation.md) | Defines what the policy can sense: body velocity, gravity direction, joint positions, and its last actions |

Here's the whole file. Read through the rewards, since that's where most of your tuning time will go. A positive weight encourages a behavior and a negative weight discourages it.

```python title="examples/basic/environment.py"
--8<-- "examples/basic/environment.py"
```

The training script, `train.py`, is mostly settings for the training algorithm. The part that matters is short. It creates the environment, adds video recording, wraps it for [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and starts training:

```python title="examples/basic/train.py"
--8<-- "examples/basic/train.py:train"
```

!!! note "Genesis Simulator"

    The scene is built with the [Genesis Simulator](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/what_is_genesis.html). If you're new to Genesis, the [Hello, Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/getting_started/hello_genesis.html) guide covers the fundamentals.

## Change something

Now make it yours. One of the rewards tells the robot how high to hold its body. Open `environment.py`, find the `height_target` reward, and lower it:

```python
"height_target": {
    "weight": -50.0,
    "fn": rewards.base_height(
        target_height=0.18,  # <~ was 0.3
    ),
},
```

Train again under a new name, so you can compare it to your first run in tensorboard:

```bash
uv run ./train.py -e go2-low
uv run ./eval.py -e go2-low
```

The robot now crawls along the ground:

<div style="display: flex; gap: 0.5em;">
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/quickstart_normal.webm" style="width: 100%;"></video>
<figcaption>Target height: 0.3</figcaption>
</figure>
<figure style="margin: 0; flex: 1;">
<video autoplay="" muted="" loop="" playsinline="" src="../media/quickstart_crouch.webm" style="width: 100%;"></video>
<figcaption>Target height: 0.18</figcaption>
</figure>
</div>

You only changed one number. You didn't tell the robot how to crawl, or where to put its legs. It worked out a new way to walk that fits the new height, and it still moves at almost the same speed. In my run, `Rewards / target_linear_velocity` ended at 0.97, compared to 0.99 in the first run.

Try changing a reward weight next, and see what the robot does with it. [Designing Rewards](rewards.md) has a few experiments to try.

## Start your own project

When you're ready to build your own environment, create a new project from the Genesis Forge template:

```bash
uvx copier copy gh:jgillick/genesis-forge my-robot
cd my-robot
uv run ./train.py
```

It asks for your project's name, then creates a copy of this example with its own `environment.py`, `train.py` and `eval.py`, ready to train. From there, swap in your robot and change the rewards. [Building an Environment](environment.md) and [Training and Evaluating](training.md) explain what's in each file.

If you'd rather set it up yourself, create a project and install Genesis Forge and a training library. We recommend RSL-RL:

```bash
uv init my-robot
cd my-robot
uv add genesis-forge tensorboard "rsl-rl-lib~=5.0"
```

If you'd rather use pip:

```bash
pip install genesis-forge tensorboard "rsl-rl-lib~=5.0"
```

Then copy `environment.py`, `train.py` and `eval.py` from the basic example as your starting point. [Building an Environment](environment.md) and [Training and Evaluating](training.md) explain what's in them.

## Troubleshooting

### Out of memory

Train with fewer robots, or on the CPU. See [Run the example](#run-the-example) for the commands.

### Training stops with a NaN error

This can happen now and then on a Mac. This is a known intermittent issue with Mac's MPS GPU backend. Run the command again, and it will usually finish. See [Training and Evaluating](training.md#training-stops-with-a-nan-error) for more.

### The robot doesn't learn the task

- Train for more iterations (`-i 300`)
- Look at the reward charts in tensorboard, to see which rewards the robot is chasing and which it's ignoring
- Tune the reward weights. See [Designing Rewards](rewards.md) for how to read the charts and the common problems
- Check that your observations are properly scaled

## Next steps

- Read [How It Works](index.md) to see what happens in each training step, and what the terms mean
- Learn how to choose and tune rewards in [Designing Rewards](rewards.md)
- Work through the [Examples](examples.md) in order. Each one builds on the last: commanded directions, contact sensors, domain randomization, rough terrain, and more.
- Drive your trained policy with a [gamepad controller](gamepad.md)
- Learn what each [manager](managers/index.md) can do
- Have a robot? Read the [deployment guide](deployment.md)

Happy training! 🚀
