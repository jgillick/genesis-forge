# Spec Files

A spec is a JSON file that describes a whole environment, and how to train it. [Genesis Forge Studio](index.md) writes specs for you, but you can also edit them by hand, or use them in your own Python. You can see a full one in [examples/basic/spec.json](https://github.com/jgillick/genesis-forge/blob/main/examples/basic/spec.json).

## Basic usage

Build an environment from a spec, the same as you would from your own class:

```python
from genesis_forge.spec import SpecEnvironment

env = SpecEnvironment.from_file("spec.json", num_envs=4096)
env.build()
```

If the spec has a mistake in it, this raises a `SpecError` that says what's wrong and where.

## What's in a spec

| Section | What it holds |
| ------- | ------------- |
| `schema_version` | The version of the spec format. It's `1`. |
| `name` | The name the studio shows |
| `imports` | Your own modules, like `["my_rewards"]` |
| `env` | The [environment's](../guide/environment.md) time step (`dt`) and episode length |
| `scene` | The robot, terrain, sensors, objects, camera and simulation settings |
| `managers` | Your [managers](../guide/managers/index.md), as a list |
| `training` | The number of environments and iterations, how often to record a video, and the RSL-RL config (`cfg`) |

Only `schema_version`, `name` and `scene`, with its robot, are required.

## Managers

Each manager has an `id`, its `class`, and its `args`. The arguments have the same names as in Python:

```json
{
  "id": "reward_manager",
  "class": "RewardManager",
  "args": {
    "cfg": {
      "height_target": {
        "weight": -50,
        "fn": {"$fn": "rewards.base_height", "args": {"target_height": 0.3}}
      }
    }
  }
}
```

## Special values

Some arguments can't be written as plain JSON, like another manager or an MDP function. For those, use an object with one of these keys:

| Key | What it stands for | Example |
| --- | ------------------ | ------- |
| `$ref` | Another part of the environment | `{"$ref": "velocity_command"}` |
| `$fn` | An MDP function, with its params | `{"$fn": "rewards.base_height", "args": {"target_height": 0.3}}` |
| `$obj` | A `NoisyValue` (a number with random noise) or a `MotorSpec` (a motor's electrical values) | `{"$obj": "NoisyValue", "args": {"value": 20, "noise": 2}}` |
| `$tensor` | A tensor. Add `"per_env": true` for one row per environment. | `{"$tensor": [0.5, 0.0]}` |
| `$code` | Anything else Python can import | `{"$code": "my_module:my_value"}` |

A `$ref` can point to:

- a manager, by its `id`
- `robot` or `terrain`
- `terrain_layout`, if the terrain is a layout
- `sensors.<name>`
- `objects.<name>`
- the function of a manager's item, by the manager's `id`, the argument it's in, and its name, like `rewards.cfg.air_time`. A [curriculum](../guide/curriculum.md) uses this to change a function's settings.
- a method of a function, like `curriculum.cfg.terrain.subterrain`, which tells a reset event which subterrain to put each robot on
- a condition from a command manager, like `velocity_command.when_stopped`, for a reward or termination's `when`

A condition can have `args`. This reward only counts while the robot is told to stand still:

```json
"stopped_dof_velocity": {
  "weight": -0.1,
  "fn": {
    "$fn": "rewards.dof_velocity_l2",
    "args": {"actuator_manager": {"$ref": "actuator_manager"}}
  },
  "when": {"$ref": "velocity_command.when_stopped", "args": {"threshold": 0.1}}
}
```

The keys of an object in JSON are always text, so write the iterations of a curriculum as text too: `"iterations": {"0": 1.0, "200": 2.0}`.

Your own functions work like the built-in ones. For example, if you have a `stay_upright` reward in `my_rewards.py`, next to the spec, import the file at the top of the spec:

```json
"imports": ["my_rewards"]
```

Then add the function to your rewards:

```json
"stay_upright": {
  "weight": 1.0,
  "fn": {"$fn": "my_rewards.stay_upright"}
}
```

## Play back a policy

This script opens the Genesis viewer, which is a live 3D window, and runs a policy you trained in the studio. Save it as `play.py`, next to your spec:

```python
from pathlib import Path

import genesis as gs

from genesis_forge.spec import Spec, SpecEnvironment
from genesis_forge.training import Experiment, load_rsl_rl_policy, run_policy
from genesis_forge.wrappers import RslRlWrapper

# Copy these from "Trained with", on the run's page
LOG_DIR = Path("/path/to/the/log/directory")
# The number in the checkpoint's name, like 349 for model_349.pt
ITERATION = 349


def main():
    # If you don't have a GPU, use gs.cpu
    gs.init(logging_level="warning", backend=gs.gpu)

    # The run keeps its own copy of the spec, as it was when it trained
    spec = Spec.from_file(LOG_DIR / "spec.json")
    exp = Experiment(
        name=spec.name,
        log_dir=LOG_DIR,
        cfg=spec.training.cfg,
        checkpoint=LOG_DIR / f"model_{ITERATION}.pt",
    )

    env = RslRlWrapper(SpecEnvironment(spec, num_envs=1, headless=False))
    env.build()

    # If your spec has a curriculum, set what it changes by iteration to what it was at this
    # checkpoint. Without this, your robot is back on the first level it trained on.
    env.iteration = ITERATION

    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)  # <~ runs until you close the viewer


if __name__ == "__main__":
    main()
```

Run it from the spec's folder, with the studio's own Python:

```bash
"$(uv tool dir)/genesis-forge-studio/bin/python" play.py
```

On Windows, in PowerShell:

```powershell
& "$(uv tool dir)\genesis-forge-studio\Scripts\python.exe" play.py
```

If you installed the studio with pip, run `python play.py`.

!!! warning "Caution"

    A checkpoint can have code in it that runs when it's loaded. Only play back policies you trained yourself, or that come from someone you trust.

## Next steps

- Look up the classes in the [Specs API](../api/other/spec.md)
- Turn a spec into plain Python with [Export to code](guide.md#export-to-code)
