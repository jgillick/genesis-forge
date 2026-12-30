# Training and Evaluating

Your environment defines the task. A training script runs it, and an evaluation script lets you watch the result. Every [example](examples.md) has both, as `train.py` and `eval.py`, and the ones in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic) are a good starting point for your own.

The examples train with [RSL-RL](https://github.com/leggedrobotics/rsl_rl), so this page does too. You can also train from an app, with [Genesis Forge Studio](../studio/index.md).

## The training script

Most of `train.py` is settings. The part that does the work is short:

```python
import genesis as gs
from rsl_rl.runners import OnPolicyRunner
from genesis_forge.training import Experiment
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

gs.init(logging_level="warning", backend=gs.gpu)  # <~ gs.cpu if you don't have a GPU

# Your RSL-RL training settings
# See full example in basic example:
# https://github.com/jgillick/genesis-forge/tree/main/examples/basic/train.py
cfg = {
    "algorithm": {"class_name": "PPO", "learning_rate": 0.001, ...},
    "actor": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], ...},
    "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], ...},
    "num_steps_per_env": 24,
    "save_interval": 100,
    ...
}

# Create the log folder, ./logs/my-robot, and save your training settings in it
exp = Experiment.create("my-robot", cfg)

# Create your environment, with thousands of robots and no viewer
env = MyEnv(num_envs=4096, headless=True)

# Record videos as it trains
env = VideoWrapper(env, video_length_sec=10, out_dir=exp.log_dir / "videos")

# Make the environment speak RSL-RL's language, and build it
env = RslRlWrapper(env)
env.build()
env.reset()

# Train
runner = OnPolicyRunner(env, exp.cfg, str(exp.log_dir), device=gs.device)
runner.learn(num_learning_iterations=155)
env.close()
```

A wrapper sits around your environment and adds something to it. The `VideoWrapper` adds recording, and the `RslRlWrapper` converts what your environment returns into what RSL-RL expects. Add the `RslRlWrapper` last.

The example scripts take the same options on the command line:

| Option | What it sets                                           | Example      |
| ------ | ------------------------------------------------------ | ------------ |
| `-n`   | The number of robots                                   | `-n 1024`    |
| `-i`   | The number of training iterations                      | `-i 300`     |
| `-d`   | The device, `gpu` or `cpu`                             | `-d cpu`     |
| `-e`   | The experiment name, which is also the log folder name | `-e go2-low` |

```bash
uv run ./train.py -n 1024 -i 300 -e my-experiment
```

The scripts get these options from `train_parser()`. Add your own options before you call `parse_args()`:

```python
from genesis_forge.training import train_parser

parser = train_parser(exp_name="my-robot", max_iterations=155)  # <~ the defaults
parser.add_argument("--terrain", type=str, default="rough")
args = parser.parse_args()
```

## Training settings

`cfg` is a dictionary of settings for the training algorithm, and will be saved with your training logs for later evaluation. Most of the examples use [RSL-RL](https://github.com/leggedrobotics/rsl_rl), and you can see a full version in the [basic example](https://github.com/jgillick/genesis-forge/tree/main/examples/basic/train.py).

For RSL-RL, these are the ones you're most likely to touch:

| Setting             | What it does                                                                                                                                               |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `num_steps_per_env` | How many steps are collected from each robot before the policy is updated. That's one iteration                                                            |
| `save_interval`     | How often the policy is saved, in iterations                                                                                                               |
| `hidden_dims`       | The size of the policy's neural network. Smaller runs faster on your robot                                                                                 |
| `obs_normalization` | Rescales your observations as it trains. Turn it on if training isn't improving                                                                            |
| `obs_groups`        | Which observations go to the policy and to the critic. See [asymmetrical observations](managers/observation.md#asymmetrical-observations-policy-vs-critic) |
| `seed`              | The random seed. Train with a few different ones before you trust a result                                                                                 |

The rest are settings for PPO, the training algorithm. The values in the examples work well for walking robots, so change your rewards before you change these.

### How many robots, and for how long?

More robots give the policy more experience on every iteration, and use more memory. The examples use 4096, which is a good default. If you run out of memory, use fewer.

There's no right number of iterations. Watch `Mean reward` in your charts. When it has been flat for a while, the policy has learned what it's going to learn from this environment. The basic example gets there in about 155 iterations, and a robot on rough terrain needs a few hundred or more.

## What gets saved

Everything from a run goes into its log folder:

```
logs/my-experiment/
├── model_0.pt      # the policy, saved every `save_interval` iterations
├── model_100.pt
├── model_154.pt    # the last iteration
├── cfgs.pkl        # the training settings, saved by Experiment.create()
├── videos/         # from the VideoWrapper
└── events.out...   # the charts, for tensorboard
```

!!! warning "Training again replaces the last run"

    `Experiment.create()` deletes the log folder before training starts. If you train twice with the same experiment name, the first run is gone. Use `-e` to give a run you want to keep its own name.

To see the charts for all of your runs:

```bash
uv run tensorboard --logdir ./logs/
```

[Designing Rewards](rewards.md#read-the-numbers) explains how to read the reward charts, and [Videos and Debug Visuals](recording.md) covers the videos.

## Evaluate the result

`eval.py` loads the last saved policy and runs it in the viewer, with one robot:

```bash
uv run ./eval.py -e my-experiment
```

To watch an earlier policy, name its checkpoint with `-c`:

```bash
uv run ./eval.py -e my-experiment -c model_100.pt
```

Here's the part of the script that does it:

```python
import genesis as gs
from genesis_forge.training import Experiment, load_rsl_rl_policy, run_policy
from genesis_forge.wrappers import RslRlWrapper

gs.init(logging_level="warning", backend=gs.gpu)  # <~ gs.cpu if you don't have a GPU

# Load the training settings, and find the last saved policy
exp = Experiment.load("my-experiment")

env = MyEnv(num_envs=1, headless=False)  # <~ one robot, with the viewer
env = RslRlWrapper(env)
env.build()

policy = load_rsl_rl_policy(env, exp)
run_policy(env, policy)  # <~ runs until you close the viewer
```

`run_policy()` is a short loop. If you need to do something on every step, write the loop yourself:

```python
obs, _ = env.reset()
with torch.no_grad():
    while True:
        actions = policy(obs)
        obs, _rews, _dones, _infos = env.step(actions)
```

This is also where you can take over. Connect a [gamepad](gamepad.md) to drive the robot yourself, or [record a video](recording.md#record-an-evaluation) of the run.

A policy that scores well can still walk badly, so always watch it before you call it done.

!!! note "Can't find your experiment?"

    `Experiment.load()` looks for a `logs` folder in the folder you run the script from, so run `train.py` and `eval.py` from the same folder. If your logs are somewhere else, set `root`:

    ```python
    exp = Experiment.load("my-experiment", root="/path/to/logs")
    ```

## Continue training

To keep training a policy you've already saved, load it before you call `learn()`:

```python
# Start a new run with the same settings as the one you're continuing
previous = Experiment.load("my-experiment")
exp = Experiment.create("my-experiment-2", previous.cfg)

runner = OnPolicyRunner(env, exp.cfg, str(exp.log_dir), device=gs.device)
runner.load(str(previous.checkpoint))  # <~ start from its last saved policy
runner.learn(num_learning_iterations=100)  # <~ 100 more iterations
```

Write to a new log folder, so the run you're loading from isn't deleted.

If your environment uses the training iteration, for a [curriculum](curriculum.md) or to [record videos](recording.md#choose-when-to-record), tell it where the last run left off before you call `learn()`:

```python
runner.load(str(previous.checkpoint))
env.iteration = runner.current_learning_iteration + 1  # <~ the next iteration to train
```

RSL-RL 5 trains the checkpoint's own iteration again, so leave out the `+ 1` if that's the version you have.

## Troubleshooting

### Training stops with a NaN error

A run that was going well can suddenly stop with `NaN actions received`, or with an error about non-finite values in an observation. `NaN` means "not a number". Once one gets into the policy, every action it produces is `NaN` too, and training can't go on.

We've seen this happen now and then on Mac computers. This is a known intermittent issue with Mac's MPS GPU backend, and not a problem with your environment. We think it's in PyTorch's support for the Mac GPU, but we haven't confirmed that yet. The same environment and settings can fail once, and then train to the end on the next run.

- **Start the run again.** A second run usually finishes.
- **Continue a long run from its last saved policy**, as shown in [Continue training](#continue-training). A lower `save_interval` in your training settings means you lose less when this happens.
- **If it stops every time**, or on another computer too, look at your environment. The error names the observation and how many environments were affected. The usual cause is a simulation that has become unstable, and a [`clip`](managers/observation.md#clipping) on that observation keeps it from reaching the policy.

If you run into this often, please [open an issue](https://github.com/jgillick/genesis-forge/issues) with the full error and your computer's details. It will help us track it down.

## Other training libraries

Genesis Forge also works with [skrl](https://skrl.readthedocs.io/en/latest/). Wrap your environment in the `SkrlEnvWrapper` in place of the `RslRlWrapper`. The [wrappers API](../api/wrappers/index.md) has the details, and the [multi-agent example](https://github.com/jgillick/genesis-forge/tree/main/examples/multi_agent_rl) trains with skrl, using a wrapper of its own. `Experiment` and `run_policy()` work with any library. Only `load_rsl_rl_policy()` is specific to RSL-RL.

## Next steps

- Choose and tune your rewards in [Designing Rewards](rewards.md)
- Watch your robot train with [Videos and Debug Visuals](recording.md)
- Get a trained policy ready for hardware in [Sim to Real](sim_to_real.md)
