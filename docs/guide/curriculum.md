# Curriculum

A curriculum starts your robot on an easy version of the task, and makes it harder as the robot gets better. It's the same way you'd teach a person: walk on flat ground before stairs, and slowly before quickly.

The `CurriculumManager` makes these changes for you while training runs. You can see it in the [terrain curriculum](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) and [gait trainer](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) examples.

## Do I need one?

Not always. Try training on the full task first. Add a curriculum when the full task is too hard to learn from the start. These are the usual signs:

- The robot never gets far enough to earn its reward, like when it's dropped onto rough terrain before it can walk.
- A strict penalty or termination makes the robot give up before it learns the goal.
- You want a wide range of commands, and the robot only learns the easy ones.

## Basic usage

Each item in the curriculum is one change, and when to make it. This one asks for smoother actions as training goes on, by changing the `action_rate` reward's weight at iterations 500 and 1500:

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
                        iterations={0: -0.005, 500: -0.02, 1500: -0.05},
                    ),
                },
            },
        )
```

The keys of `iterations` are training iterations, and each value holds until the next one starts. So the weight is -0.005 until iteration 500, then -0.02 until iteration 1500, and -0.05 from then on.

## Tell it the training iteration

Your environment only counts steps, so tell it how many steps are in each training iteration. Pass `steps_per_iteration` when you create your environment in `train.py`:

```python
env = MyEnv(
    num_envs=4096,
    # For skrl, this is your agent's `rollouts` setting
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

When you resume from a checkpoint, set `env.iteration` too. Otherwise the curriculum starts over:

```python
runner.load(checkpoint_path)
env.iteration = runner.current_learning_iteration
```

## What you can change

These are the changes in `genesis_forge.mdp.curriculum`:

| Function        | What it changes                                                                       |
| --------------- | ------------------------------------------------------------------------------------- |
| `reward_weight` | A reward's weight                                                                     |
| `fn_param`      | A setting of a reward, termination, observation or event function                     |
| `command_range` | A command manager's range, like the velocity commands                                 |
| `terrain_level` | Each robot's terrain level. See [one level for each robot](#one-level-for-each-robot) |

The first three can either set a value at fixed iterations, or add to it a little at a time:

```python
# Set the weight at iterations 500 and 1500
curriculum.reward_weight(
    reward="action_rate",
    iterations={0: -0.005, 500: -0.02, 1500: -0.05},
)

# Add -0.005 to the weight each time, and stop at -0.05
curriculum.reward_weight(reward="action_rate", increment=-0.005, limit=-0.05)
```

An `increment` is added on every training iteration, unless you give the item a `when` condition. See [advance when the robot is ready](#advance-when-the-robot-is-ready).

### Function settings

`fn_param` changes a setting on one of your functions, like the `target_height` of a `base_height` reward. Create the function first, then give it to both the reward manager and the curriculum:

```python
height = rewards.base_height(target_height=0.3)
self.reward_manager = RewardManager(
    self,
    cfg={
        "height": {"weight": -50.0, "fn": height},
        # ...
    },
)

self.curriculum_manager = CurriculumManager(
    self,
    cfg={
        "height": {
            "fn": curriculum.fn_param(
                target=height,
                param="target_height",
                iterations={0: 0.3, 1000: 0.35},
            ),
        },
    },
)
```

This asks the robot to stand taller from iteration 1000. It works the same way for termination, observation and event functions. To change your own manager, see [changes to your own manager](#changes-to-your-own-manager).

### Command ranges

`command_range` widens the range of commands the robot is given. Each stage only needs the ranges it changes, and the others stay as they are:

```python
"velocity": {
    "fn": curriculum.command_range(
        command=self.velocity_command,
        iterations={
            0: {"lin_vel_x": (-0.3, 0.3)},
            1000: {"lin_vel_x": (-0.6, 0.6)},
            2000: {"lin_vel_x": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)},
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

There's also `reward_below`, which is the opposite of `reward_at_least`.

Pick a threshold from your own training charts. Look at what the reward reaches when the robot is doing the task well, and set the threshold a little below that.

The [gait trainer example](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) uses this to add new gaits and higher foot clearance as the robot masters the ones it has.

## One level for each robot

In the examples above, every robot gets the harder task at the same time. With thousands of robots, you can also give each one its own terrain level. A robot that's doing well moves up, and one that's struggling moves back down, so each robot always has a task it can learn from.

This takes three pieces: a terrain with a `level` on each subterrain, a `terrain_level` item that tracks each robot's level, and a reset event that places each robot on its level.

```python
TERRAIN_LEVELS = 5


class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50, max_episode_length_sec=20)
        self.scene = gs.Scene(show_viewer=not headless)

        # 1. One subterrain for each level, getting rougher with each one
        self.terrain_layout = terrain.TerrainLayout(
            self.scene,
            subterrain_size=(12.0, 12.0),
            vertical_scale=0.001,
            grid=[
                [
                    terrain.RandomUniform(
                        level=level,
                        min_height=0.0,
                        max_height=0.05 * level,  # <~ level 0 is flat
                        step=0.01,
                    )
                ]
                for level in range(TERRAIN_LEVELS)
            ],
        )

        self.robot = self.scene.add_entity(gs.morphs.URDF(file="my_robot.urdf"))

    def config(self):
        self.terrain_manager = TerrainManager(self, layout=self.terrain_layout)

        # 2. Each robot's level, which changes when its episode ends
        self.terrain_curriculum = curriculum.terrain_level(
            terrain_manager=self.terrain_manager,
            # How well each robot followed its commands, from 0 to 1
            promote=curriculum.reward_at_least(
                reward="command_linear_velocity", threshold=0.8, per_env=True
            ),
            demote=curriculum.reward_below(
                reward="command_linear_velocity", threshold=0.5, per_env=True
            ),
        )

        # 3. When a robot resets, place it near the center of the subterrain for its level
        self.event_manager = EventManager(
            self,
            on_reset={
                "position": {
                    "fn": reset.subterrain_center(
                        terrain_manager=self.terrain_manager,
                        subterrain=self.terrain_curriculum.subterrain,
                        radius=0.5,
                        height_offset=0.4,
                    ),
                },
            },
        )

        # ... rewards, terminations, observations

        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                "terrain": {"fn": self.terrain_curriculum},
            },
        )
```

Robots start on the lowest level. Several subterrains can share a level, and a robot moving to that level is placed on one of them at random. The level numbers don't need to be consecutive, since only their order matters.

When a robot's episode ends, it moves up a level if `promote` is true, and down a level if `demote` is true or the robot fell (a termination that isn't a time out). Pass `demote_terminated=False` if falling shouldn't count. A robot that makes it past the top level starts over on a random level, so the policy keeps practicing the easier ones.

`per_env=True` makes each condition give one answer for each robot, from that robot's own episode, rather than one answer for all of them. Each robot starts near the center of its subterrain, so every robot has the same ground to cross to reach the edge. The [Terrain Manager](managers/terrain.md#start-at-the-center) page has more on placing robots.

The [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) is the full version of this, with five levels from flat ground to big bumps.

### Move up by distance

Instead of a reward, you can move a robot up when it gets far enough from where it started. On rough ground, a robot that reaches the edge of its subterrain has learned to cross it, whichever way it walked. With 12m subterrains and robots starting in the middle, the edge is 6m away:

```python
self.terrain_curriculum = curriculum.terrain_level(
    terrain_manager=self.terrain_manager,
    promote=curriculum.distance_at_least(distance=6.0),  # <~ reached the edge
    demote=curriculum.distance_below(distance=2.0),  # <~ barely got anywhere
)
```

The distance is measured across the ground, from where your reset event placed the robot to where it is when its episode ends. Both conditions measure `env.robot`, or pass `entity` to measure something else.

Distance is the simpler choice, and it's what Isaac Lab's rough terrain tasks use. A reward like `command_linear_velocity` is the better choice when some of your commands are slow or ask the robot to stand still, since a robot doing exactly what it was told might not go anywhere. You can mix the two, like promoting on distance and demoting on a poor reward.

## Write your own

An item's `fn` can be any function. A function of `(env)` runs at the start of each training iteration, for all the robots at once. A function of `(env, envs_idx)` runs for each robot as its episode ends, with `envs_idx` holding the robots whose episodes just ended:

```python
def harder_pushes(env):
    # Every robot, once per iteration
    ...


def reset_difficulty(env, envs_idx):
    # Only the robots in envs_idx
    ...
```

If your change has settings, or you'd like it to show up in your charts, subclass `CurriculumMdpFn` (or `PerEnvCurriculumMdpFn` for one robot at a time) and return the values to log from `logging_values()`. To take `iterations` like the built-in changes do, use `curriculum.current_stage()` to find the stage for the current iteration:

```python
@dataclass(kw_only=True, eq=False)
class episode_length(CurriculumMdpFn):
    iterations: dict[int, float]

    def __call__(self, env):
        stage = curriculum.current_stage(self.iterations, env.iteration)
        if stage is not None:
            env.set_max_episode_length(self.iterations[stage])

    def logging_values(self):
        return {"seconds": self.env.max_episode_length_sec}
```

### Changes to your own manager

If you've written your own manager, give it a method of `(env)` and pass the method as the item's `fn`. The manager keeps its own rules, like how far to step and where to stop, and the curriculum only decides when.

The [gait trainer example](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) does this to add gaits as the robot learns them:

```python
class GaitCommandManager(CommandManager):
    def add_gait(self, env: GenesisEnv):
        """Train on the next gait."""
        self._num_gaits = min(self._num_gaits + 1, len(GAIT_OFFSETS))


# In your environment's config()
self.curriculum_manager = CurriculumManager(
    self,
    cfg={
        "gaits": {
            "when": curriculum.reward_at_least(
                reward="gait_phase_reward", threshold=0.75
            ),
            "fn": self.gait_command_manager.add_gait,
            "cooldown_iterations": 4,
        },
    },
)
```

The curriculum manager doesn't log anything for a method, so log the values you'd like to chart from your manager.

## Turn it off for evaluation

When you evaluate or play a trained policy, you usually want the final version of the task, without the curriculum moving things around. Set `enabled` to `False`:

```python
self.curriculum_manager = CurriculumManager(self, cfg={...})
self.curriculum_manager.enabled = self._mode == "train"
```

Each setting then stays as you configured it. For terrain levels, pass `start_level` to put every robot on the level you want to evaluate on.

## Chart your curriculum

The manager logs the values each item sets, so you can see them next to your rewards. They show up as `Curriculum / <item> / <value>`, like `Curriculum / action_rate / weight`, `Curriculum / velocity / lin_vel_x max` or `Curriculum / terrain / level_mean`.

When the curriculum moves on, expect your reward charts to dip. The task just got harder, so a lower score for a while is normal.

## Common problems

| What you see                                    | Likely cause                                                 | What to try                                                                |
| ----------------------------------------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------- |
| Every stage arrives in the first few iterations | `steps_per_iteration` isn't set                              | Pass it when you create your environment. See [Tell it the training iteration](#tell-it-the-training-iteration) |
| The curriculum starts over when you resume      | `env.iteration` wasn't set from the checkpoint               | See [Tell it the training iteration](#tell-it-the-training-iteration)       |
| The curriculum never moves on                   | The threshold is higher than the reward ever reaches         | Check the reward's chart, and lower the threshold                          |
| It moves on, and then the robot falls apart     | The step up is too big                                       | Make smaller steps, or let it move back down                               |
| It races to the top in the first few iterations | The threshold is too low, or it's checking too often         | Raise the threshold, or raise `cooldown_iterations`                        |
| The robot gets worse at the easy version        | It only practices the hardest level                          | Keep some of the easy version in the mix                                   |

## Next steps

- See all the ways to change a reward in the [Reward Manager](managers/reward.md#dynamic-reward-adjustment)
- Build terrain levels with the [Terrain Manager](managers/terrain.md)
- Run the [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum)
- Read the [CurriculumManager API](../api/managers/curriculum.md) and the [curriculum functions](../api/mdp/curriculum.md)
