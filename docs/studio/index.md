# Genesis Forge Studio

Genesis Forge Studio is an app for training robots with reinforcement learning. You build your robot's environment, train it, and watch it learn, all in one place and without writing code.

![The studio's builder, with the Go2 robot](../media/studio/builder.jpg)

It runs on your own computer, on a Mac with Apple silicon, Linux or Windows (Windows + GPU is still untested, so let us know if you try it). You don't need an NVIDIA GPU to run the studio.

👋 **[Train your first robot](first_robot.md)** &nbsp;·&nbsp; ⚙️ **[Install the studio](guide.md#install-and-start)**

## What you can do

- **[Build an environment](guide.md#build-an-environment).** Pick a robot, or bring your own URDF or MJCF file. Then choose what it can sense and control, and what it's rewarded for.
- **[Write your own functions](guide.md#write-your-own).** When none of the built-in rewards, observations or terminations fit, write one in Python and try it on your robot, without leaving the studio.
- **[Watch it learn](guide.md#watch-it-learn).** Follow the charts and videos of each run as it trains, and see what you changed since the last one.
- **[Deploy it to a robot](guide.md#deploy-to-a-robot).** Download your trained policy, with a Python script to run it on your robot.
- **[Get help from an AI assistant](guide.md#work-with-an-ai-assistant).** Connect one like Claude Code, and it can change your environment, write rewards and start training runs for you.

![A training run](../media/studio/run.jpg)

## How it works

The studio is built on Genesis Forge, so it uses the same [managers](../guide/managers/index.md) and training as the Python framework. There are four words you'll see a lot:

- **Workspace:** the folder on your computer where your environments and training runs are kept.
- **Experiment:** one environment that you train. It's either a spec or a Python project.
- **Spec:** a JSON file that describes an environment, and how to train it. The studio writes it for you.
- **Run:** one training session of an experiment, with its charts, videos and trained policies.

## Should I use the Studio or Python?

**Start in the Studio** if you're new to this, or you want to try out ideas without setting up a project.

**Start in Python** if you want to train with a library other than RSL-RL, or your environment needs its own code in each step, beyond rewards, observations and terminations. The [Quick Start](../guide/quick_start.md) shows you how.

You can also move from one to the other. [Export to code](guide.md#export-to-code) turns a spec into a regular Python project, but there's no way to turn Python back into a spec. The Studio can also train and chart the Python projects you already have.

## Next steps

- [Your First Robot in the Studio](first_robot.md): go from installing the studio to a walking robot.
- [Studio Guide](guide.md): everything the studio can do, its options, and troubleshooting.
- [Spec Files](specs.md): the spec format, and using a spec in your own Python.
