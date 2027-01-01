# Curriculum

A curriculum starts your robot on an easy version of the task, and makes it harder as the robot gets better. It's the same way you'd teach a person: walk on flat ground before stairs, and slowly before quickly.

The `CurriculumManager` makes these changes for you while training runs. You can see it in the [terrain curriculum](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) and [gait trainer](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) examples.

## Do I need one?

Not always. Try training on the full task first. Add a curriculum when the full task is too hard to learn from the start. These are the usual signs:

- The robot never gets far enough to earn its reward, like when it's dropped onto rough terrain before it can walk.
- A strict penalty or termination makes the robot give up before it learns the goal.
- You want a wide range of commands, and the robot only learns the easy ones.

## Basic usage

Each item in the curriculum defines one change, and when to make it. This one asks for smoother actions as training progresses, by changing the `action_rate` reward's weight at iterations 500 and 1500:

```python
from genesis_forge import ManagedEnvironment
from genesis_forge.managers import CurriculumManager, RewardManager
from genesis_forge.mdp import curriculum, rewards


class MyEnv(ManagedEnvironment):
    def config(self):
        self.reward_manager = RewardManager(
            self,
            cfg={
                "action_rate": {
                    "weight": -0.005,
                    "fn": rewards.action_rate_l2(),
                },
                # ...
            },
        )

        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "action_rate": {
                    "fn": curriculum.reward_weight(
                        reward="action_rate",
                        iterations={
                            500: -0.02,
                            1500: -0.05,
                        },
                    ),
                },
            },
        )
```

The weight starts at the `-0.005` you gave the reward manager, changes to `-0.02` at training iteration `500`, and to `-0.05` at `1500`. You only need a value for iteration `0` if you want to start from something else.

## Tell it the training iteration

Your environment only counts steps, so tell it how many steps are in each training iteration. Pass `steps_per_iteration` when you create your environment in `train.py`:

```python
env = MyEnv(
    num_envs=4096,
    steps_per_iteration=cfg["num_steps_per_env"],
)
```

And hand it to `super().__init__()` in your environment:

```python
class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, steps_per_iteration: int | None = None):
        super().__init__(
            num_envs=num_envs,
            dt=1 / 50,
            steps_per_iteration=steps_per_iteration,
        )
```

Your RL library already has this number in its training config:

- **RSL-RL:** `num_steps_per_env`
- **skrl:** `rollouts`, in your agent's config

When you resume from a checkpoint, set `env.iteration` too. Otherwise the curriculum starts over:

```python
runner.load(checkpoint_path)
env.iteration = runner.current_learning_iteration + 1  # <~ the next iteration to train
```

RSL-RL 5 trains the checkpoint's own iteration again, so leave out the `+ 1` if that's the version you have.

That's enough for values set at fixed iterations. Increments and terrain levels depend on how training went, so save how far they've got in the checkpoint. RSL-RL saves the checkpoints itself while it trains, and it doesn't know about your curriculum. To add it, make your own runner and use that in place of `OnPolicyRunner`:

```python
from rsl_rl.runners import OnPolicyRunner


class CurriculumRunner(OnPolicyRunner):
    def save(self, path, infos=None):
        curriculum = self.env.unwrapped.curriculum_manager
        super().save(path, {**(infos or {}), "curriculum": curriculum.state_dict()})
```

Then load it when you resume, and reset the environment so every episode starts with it:

```python
infos = runner.load(checkpoint_path) or {}
env.iteration = runner.current_learning_iteration + 1

# A checkpoint from before you added your own runner doesn't have the curriculum
if "curriculum" in infos:
    env.unwrapped.curriculum_manager.load_state_dict(infos["curriculum"])
env.reset()
```

## What you can change

These are the changes built into `genesis_forge.mdp.curriculum`:

| Function        | What it changes                                                                       |
| --------------- | ------------------------------------------------------------------------------------- |
| `reward_weight` | A reward's weight                                                                     |
| `fn_param`      | A setting of a reward, termination, observation or event function                     |
| `command_range` | A command manager's range, like the velocity commands                                 |
| `terrain_level` | Each robot's terrain level. See [one terrain level for each robot](#one-terrain-level-for-each-robot) |

The first three can either set a value at fixed iterations, or add to it a little at a time. An `increment` usually goes with a `when` condition, so the value only changes while the robot is doing well:

```python
# Change the weight at iterations 500 and 1500
"action_rate": {
    "fn": curriculum.reward_weight(
        reward="action_rate",
        iterations={
            500: -0.02,
            1500: -0.05,
        },
    ),
},

# Or, add -0.005 to the weight each iteration the robot is walking well, down to -0.05
"action_rate": {
    "when": curriculum.reward_at_least(
        reward="command_linear_velocity", threshold=0.8
    ),
    "fn": curriculum.reward_weight(
        reward="action_rate", increment=-0.005, limit=-0.05
    ),
},
```

There's more on the `when` option in [advance when the robot is ready](#advance-when-the-robot-is-ready).

### Function settings

`fn_param` changes a setting on one of your MDP functions, like the `target_height` param of a `base_height` reward.

```python
height_reward_fn = rewards.base_height(target_height=0.3)

self.reward_manager = RewardManager(
    self,
    cfg={
        "height": {"weight": -50.0, "fn": height_reward_fn},
        # ...
    },
)

self.curriculum_manager = CurriculumManager(
    self,
    cfg={
        "height": {
            "fn": curriculum.fn_param(
                target=height_reward_fn,
                param="target_height",
                iterations={1000: 0.35},
            ),
        },
    },
)
```

This asks the robot to stand taller from iteration 1000 onward. The `curriculum.fn_param` function works the same way for termination, observation and event functions. To change anything else, [write your own](#write-your-own).

### Command ranges

`command_range` widens the range of commands the robot is given. Each iteration only needs the ranges that change:

```python
"velocity": {
    "fn": curriculum.command_range(
        command=self.velocity_command,
        iterations={
            1000: {"lin_vel_x": (-0.6, 0.6)},
            2000: {
                "lin_vel_x": (-1.0, 1.0),
                "ang_vel_z": (-1.0, 1.0),
            },
        },
    ),
},
```

## Advance when the robot is ready

Setting `iterations` changes the task on a fixed schedule. That's simple, but it doesn't know if your robot is ready. If it learns slower than you guessed, the task gets harder anyway.

It's better to check how the robot is doing, and only move on when it's doing well. Give the item a `when` condition, and it only runs when the condition is true. `reward_at_least` is true when the latest average of one of your rewards, before its weight is applied, reaches a threshold.

This example starts with slow commands, and raises the top speed whenever the robot is following them well:

```python
MAX_SPEED = 1.0


class MyEnv(ManagedEnvironment):
    def config(self):
        self.velocity_command = VelocityCommandManager(
            self,
            range={
                "lin_vel_x": (-0.3, 0.3),  # <~ start slow
                "lin_vel_y": (-0.3, 0.3),
                "ang_vel_z": (-1.0, 1.0),
            },
        )

        self.reward_manager = RewardManager(
            self,
            cfg={
                "command_linear_velocity": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,
                    ),
                },
                # ...
            },
        )

        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "top_speed": {
                    # 1.0 is a perfect score for this reward
                    "when": curriculum.reward_at_least(
                        reward="command_linear_velocity", threshold=0.8
                    ),
                    # Widen the range by 0.1 m/s in each direction, up to the limit
                    "fn": curriculum.command_range(
                        command=self.velocity_command,
                        increment={"lin_vel_x": 0.1},
                        limit={"lin_vel_x": MAX_SPEED},
                    ),
                    # After a change, give the robot 5 iterations at the new speed
                    # before checking again
                    "cooldown_iterations": 5,
                },
            },
        )
```

The condition is checked once per training iteration, not on every step, because the policy only learns between iterations. Checking on every step would raise the speed several times before the robot had learned anything new.

Even one iteration is usually too soon to see how the robot handles the new speed, so `cooldown_iterations` waits a few more before checking again.

Pick a threshold from your own training charts. Look at what the reward reaches when the robot is doing the task well, and set the threshold a little below that.

The [gait trainer example](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) uses this to add new gaits and higher foot clearance as the robot masters the ones it has.

## One terrain level for each robot

In the examples above, every robot gets the harder task at the same time. With thousands of robots, you can also give each one its own terrain level. A robot that's doing well moves up, and one that's struggling moves back down, so each robot always has a task it can learn from.

This takes three pieces, which are numbered in the code below:

1. A terrain with a `level` on each subterrain.
2. `curriculum.terrain_level`, which moves each robot up or down a level when its episode ends.
3. A reset event that places each robot on its level.

```python
TERRAIN_LEVELS = 5


class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        # ... initializations

        # 1. One subterrain for each level, getting rougher with each one
        self.terrain_layout = terrain.TerrainLayout(
            self.scene,
            subterrain_size=(12.0, 12.0),
            grid=[
                [
                    terrain.RandomUniform(
                        level=level,  # <~ the level of this subterrain
                        min_height=0.0,
                        max_height=0.05 * level,  # <~ level 0 is flat
                        step=0.01,
                    )
                ]
                for level in range(TERRAIN_LEVELS)
            ],
        )

    def config(self):
        self.terrain_manager = TerrainManager(self, layout=self.terrain_layout)

        # 2. Move each robot up or down a level when its episode ends
        self.terrain_curriculum = curriculum.terrain_level(
            terrain_manager=self.terrain_manager,
            # How well each robot followed its commands, from 0 to 1
            promote=curriculum.reward_at_least(
                reward="command_linear_velocity", threshold=0.8
            ),
            demote=curriculum.reward_below(
                reward="command_linear_velocity", threshold=0.5
            ),
        )

        # 3. When a robot resets, place it at the center of the subterrain for its level
        self.event_manager = EventManager(
            self,
            on_reset={
                "position": {
                    "fn": reset.subterrain_center(
                        terrain_manager=self.terrain_manager,
                        subterrain=self.terrain_curriculum.subterrain,
                        height_offset=0.4,
                    ),
                },
            },
        )

        # ... rewards, terminations, observations

        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "terrain": {"fn": self.terrain_curriculum},  # <~ from step 2
            },
        )
```

When a robot's episode ends, it moves up a level if `promote` is true, and down a level if `demote` is true or the episode ended in a termination, like a fall. A robot that makes it past the top level starts over on a random level, so the policy keeps practicing the easier ones.

Here, `reward_at_least` and `reward_below` check each robot's own episode, rather than the average of all of them. See the [Terrain Manager](managers/terrain.md#placing-robots) page for more on placing robots.

The [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) is the full version of this, with five levels from flat ground to big bumps.

## Write your own

An item's `fn` can be any function, including a method on one of your own managers. A function of `(env)` runs at the start of each training iteration, for all the robots at once. A function of `(env, envs_idx)` runs for each robot as its episode ends, with `envs_idx` holding the robots whose episodes just ended:

```python
def harder_pushes(env):
    # Every robot, once per iteration
    ...


def reset_difficulty(env, envs_idx):
    # Only the robots in envs_idx
    ...
```

If your change has settings, subclass `CurriculumMdpFn`. It takes the same arguments, `(env)` or `(env, envs_idx)`:

```python
@dataclass(kw_only=True, eq=False)
class longer_episodes(CurriculumMdpFn):
    seconds: float
    limit: float

    def __call__(self, env):
        length = env.max_episode_length_sec + self.seconds
        env.set_max_episode_length(min(length, self.limit))
```

Then use it like any other change:

```python
"episode_length": {
    "when": curriculum.reward_at_least(
        reward="command_linear_velocity", threshold=0.8
    ),
    "fn": longer_episodes(seconds=1.0, limit=20.0),
    "cooldown_iterations": 5,
},
```

## Turn it off for evaluation

When you evaluate a trained policy, you want the full task from the start, and nothing changing while you watch. With the curriculum off, every setting stays at the value you configured, and that's usually the easy version. So turn it off, and configure the full task too:

```python
class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, training: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50)
        self.training = training

    def config(self):
        # Start slow when training, and evaluate at full speed
        top_speed = 0.3 if self.training else 1.0
        self.velocity_command = VelocityCommandManager(
            self,
            range={
                "lin_vel_x": (-top_speed, top_speed),
                "lin_vel_y": (-0.3, 0.3),
                "ang_vel_z": (-1.0, 1.0),
            },
        )

        self.curriculum_manager = CurriculumManager(
            self,
            enabled=self.training,
            cfg={
                # ...
            },
        )
```

Then create it with `MyEnv(training=False)` in your evaluation script. For terrain levels, pass `start_level` to `terrain_level` to choose the level every robot is evaluated on.

## Chart your curriculum

You can follow your curriculum in the same training charts as your rewards. Look for names that start with `Curriculum`, like `Curriculum / action_rate / weight`, `Curriculum / velocity / lin_vel_x max` or `Curriculum / terrain / level_mean`.

When the curriculum moves on, expect your reward charts to dip. The task just got harder, so a lower score for a while is normal.

## Common problems

| What you see                                    | Likely cause                                         | What to try                                                                                                     |
| ----------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Every change comes in the first few iterations  | `steps_per_iteration` isn't set                      | Pass it when you create your environment. See [Tell it the training iteration](#tell-it-the-training-iteration) |
| The curriculum starts over when you resume      | `env.iteration` wasn't set from the checkpoint       | See [Tell it the training iteration](#tell-it-the-training-iteration)                                           |
| The curriculum never moves on                   | The threshold is higher than the reward ever reaches | Check the reward's chart, and lower the threshold                                                               |
| It moves on, and then the robot falls apart     | The step up is too big                               | Make smaller steps, or let it move back down                                                                    |
| It races to the top in the first few iterations | The threshold is too low, or it's checking too often | Raise the threshold, or raise `cooldown_iterations`                                                             |
| The robot gets worse at the easy version        | It only practices the hardest level                  | Keep some of the easy version in the mix                                                                        |

## Next steps

- See all the ways to change a reward in the [Reward Manager](managers/reward.md#dynamic-reward-adjustment)
- Build terrain levels with the [Terrain Manager](managers/terrain.md)
- Run the [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum)
- Read the [CurriculumManager API](../api/managers/curriculum.md) and the [curriculum functions](../api/mdp/curriculum.md)
