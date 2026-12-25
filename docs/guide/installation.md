# ⚙️ Installation

Genesis Forge installs like any other Python package. If you only want to try it out, the [Quick Start](quick_start.md) runs an example without installing anything yourself.

## What you'll need

- Python 3.10 or newer. The exact versions depend on [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/overview/installation.html), and uv or pip will tell you if yours isn't supported.
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

You don't need an NVIDIA GPU. Genesis Forge trains on a Mac, an AMD or NVIDIA GPU, or a CPU.

!!! note "Training on a Mac"

    On a Mac, a training run can occasionally stop with a `NaN` error. This is a known intermittent issue with Mac's MPS GPU backend. Starting it again usually works. See [Training stops with a NaN error](training.md#training-stops-with-a-nan-error) for what to do.

## Install Genesis Forge

### With uv (recommended)

Add Genesis Forge to your [uv](https://docs.astral.sh/uv/) project:

```shell
uv add genesis-forge
```

If you don't have a project yet, create one first:

```shell
uv init my-robot
cd my-robot
uv add genesis-forge
```

### With pip

```shell
pip install genesis-forge
```

## Genesis Forge Studio

The [studio](../studio/index.md) is an app to build and train environments without writing code. It has its own installer, and you don't need Python or anything else on this page first. See [Install and start](../studio/guide.md#install-and-start).

## Add a training library

Genesis Forge builds the environment, and a training library trains the policy in it. We recommend [RSL-RL](https://github.com/leggedrobotics/rsl_rl), which is what the examples use:

```shell
uv add tensorboard "rsl-rl-lib~=5.0"
```

Or with pip:

```shell
pip install tensorboard "rsl-rl-lib~=5.0"
```

[skrl](https://skrl.readthedocs.io/en/latest/) is also supported.

## On your robot

Your robot doesn't need Genesis Forge or the simulator. It only needs `genesis-forge-runtime`, a small package that depends on numpy. See [Deploy to Robot](deployment.md) for how to use it.

```shell
pip install genesis-forge-runtime
```

## From source

To install the latest development version:

```shell
git clone https://github.com/jgillick/genesis-forge.git
cd genesis-forge
uv sync
```

Or with pip:

```shell
pip install -e packages/genesis-forge-runtime -e packages/genesis-forge
```

## Next steps

- Train your first robot in the [Quick Start](quick_start.md)
- Work through the [Examples](examples.md), one at a time
- New to reinforcement learning? Read [How It Works](index.md)
