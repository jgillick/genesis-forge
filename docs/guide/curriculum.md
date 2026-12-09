# Curriculum

A curriculum starts your robot on an easy version of the task, and makes it harder as the robot gets better. It's the same way you'd teach a person: walk on flat ground before stairs, and slowly before quickly.

Genesis Forge doesn't have a curriculum manager (yet). A curriculum is a few lines of your own code that change a setting while training runs, and nearly every setting can be changed this way.

## Do I need one?

Not always. Try training on the full task first. Add a curriculum when the full task is too hard to learn from the start. These are the usual signs:

- The robot never gets far enough to earn its reward, like when it's dropped onto rough terrain before it can walk.
- A strict penalty or termination makes the robot give up before it learns the goal.
- You want a wide range of commands, and the robot only learns the easy ones.

## Where the code goes

Write a method that changes your settings, and call it from `step()`:

```python
class MyEnv(ManagedEnvironment):
    def config(self):
        self.reward_manager = RewardManager(
            self,
            cfg={
                "height": {
                    "weight": -50.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
                "action_rate": {
                    "weight": -0.005,
                    "fn": rewards.action_rate_l2(),
                },
                # ...
            },
        )

    def step(self, actions):
        self.update_curriculum()
        return super().step(actions)

    def update_curriculum(self):
        if self.step_count == 20_000:
            # Once it can walk, ask for smoother actions
            self.reward_manager.cfg["action_rate"].weight = -0.02
        elif self.step_count == 50_000:
            # Then ask it to stand taller
            self.reward_manager.cfg["height"].fn.target_height = 0.35
```

Assign your managers to `self`, like `self.reward_manager` above, so you can reach them later.

`step_count` is the number of times `step()` has been called. With RSL-RL's `num_steps_per_env` set to 24, that's 24 steps for every training iteration, so step 20,000 is around iteration 830.

## What you can change

| What                    | How                                                                  |
| ----------------------- | -------------------------------------------------------------------- |
| A reward's weight       | `self.reward_manager.cfg["action_rate"].weight = -0.02`              |
| A reward's setting      | `self.reward_manager.cfg["height"].fn.target_height = 0.35`          |
| A termination's setting | `self.termination_manager.term_cfg["fall_over"].fn.limit_angle = 20` |
| The command range       | `self.velocity_command.increment_range("lin_vel_x", 0.1, limit=1.0)` |
| Which terrain it's on   | See [one level for each robot](#one-level-for-each-robot)            |

Any setting you gave to a reward, termination, observation or event function when you created it can be changed the same way, through `.fn`.

To raise or lower a number a little at a time, use `increment_param`. It stops at the limit:

```python
# Raise the target height by 1 cm, up to 40 cm
self.reward_manager.cfg["height"].increment_param("target_height", 0.01, limit=0.4)
```

## Advance when the robot is ready

The example above changes the task at fixed steps. That's simple, but it doesn't know if your robot is ready. If it learns slower than you guessed, the task gets harder anyway.

It's better to check how the robot is doing, and only move on when it's doing well. `last_episode_mean_reward` gives you the latest average for one of your rewards, before its weight is applied. This example starts with slow commands, and raises the top speed whenever the robot is following them well:

```python
CURRICULUM_CHECK_EVERY_STEPS = 100
MAX_SPEED = 1.0


class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50, max_episode_length_sec=20)
        self._next_curriculum_check = CURRICULUM_CHECK_EVERY_STEPS
        # ...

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

    def step(self, actions):
        self.update_curriculum()
        return super().step(actions)

    def update_curriculum(self):
        # Only check every 100 steps
        if self.step_count < self._next_curriculum_check:
            return
        self._next_curriculum_check = self.step_count + CURRICULUM_CHECK_EVERY_STEPS

        # 1.0 is a perfect score for this reward
        tracking = self.reward_manager.last_episode_mean_reward("command_linear_velocity")
        if tracking > 0.8:
            # Widen the range by 0.1 m/s in each direction, up to the limit
            self.velocity_command.increment_range("lin_vel_x", 0.1, limit=MAX_SPEED)
            self.velocity_command.increment_range("lin_vel_y", 0.1, limit=MAX_SPEED)
```

Pick a threshold from your own training charts. Look at what the reward reaches when the robot is doing the task well, and set the threshold a little below that.

The [gait trainer example](https://github.com/jgillick/genesis-forge/tree/main/examples/gait_trainer) uses this to add new gaits and higher foot clearance as the robot masters the ones it has.

## One level for each robot

In the examples above, every robot gets the harder task at the same time. With thousands of robots, you can also give each one its own subterrain level. A robot that's doing well moves up, and one that's struggling moves back down, so each robot always has a task it can learn from.

This takes three pieces: a terrain with one subterrain for each level, a tensor that holds each robot's level, and a check that updates the level when a robot's episode ends.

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
                        name=f"level_{level}",
                        min_height=0.0,
                        max_height=0.05 * level,  # <~ level 0 is flat
                        step=0.01,
                    )
                ]
                for level in range(TERRAIN_LEVELS)
            ],
        )

        # 2. The level of each robot. They all start on level 0, which is flat
        self.level = torch.zeros(num_envs, dtype=torch.long, device=gs.device)

        self.robot = self.scene.add_entity(gs.morphs.URDF(file="my_robot.urdf"))

    def config(self):
        self.terrain_manager = TerrainManager(self, layout=self.terrain_layout)

        # When a robot resets, place it on the subterrain for its level
        self.event_manager = EventManager(
            self,
            on_reset={
                "position": {
                    "fn": reset.randomize_terrain_position(
                        entity=self.robot,
                        terrain_manager=self.terrain_manager,
                        subterrain=self.level,  # <~ one subterrain index for each robot
                        height_offset=0.4,
                    ),
                },
            },
        )
        # ...

    def reset(self, envs_idx=None):
        # 3. Update the levels of the robots whose episodes just ended, before they're placed
        if envs_idx is not None:
            self.update_levels(envs_idx)
        return super().reset(envs_idx)

    def update_levels(self, envs_idx):
        # How well each of these robots followed its commands, from 0 to 1
        tracking = self.reward_manager.episode_mean_reward_for_envs(
            "command_linear_velocity", envs_idx
        )

        level = self.level[envs_idx]
        level[tracking > 0.8] += 1  # <~ doing well, so move up
        level[tracking < 0.5] -= 1  # <~ struggling, so move back down
        self.level[envs_idx] = level.clamp(0, TERRAIN_LEVELS - 1)
```

The reset function holds on to the `self.level` tensor, so changing a value in it is all it takes to move a robot. The [Terrain Manager](managers/terrain.md#a-subterrain-for-each-robot) page has more on placing robots.

The [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum) is the full version of this, with five levels from flat ground to big bumps. It also sends a robot that passes the top level back to a random one, so the policy keeps practicing the easy levels.

## Chart your curriculum

Log the curriculum's progress with a [Monitor](managers/monitor.md), so you can see it next to your rewards:

```python
Monitor(
    self,
    logging_tag="Curriculum",
    cfg={
        # One number for every robot
        "top_speed": {
            "fn": lambda env: self.velocity_command.range["lin_vel_x"][1],
        },
        # One number for each robot
        "terrain_level": {
            "fn": lambda env: self.level.float(),
            "reduce": ["mean", "max"],
        },
    },
)
```

This adds `Curriculum / top_speed`, `Curriculum / terrain_level` and `Curriculum / terrain_level_max` to your charts.

When the curriculum moves on, expect your reward charts to dip. The task just got harder, so a lower score for a while is normal.

## Common problems

| What you see                                    | Likely cause                                           | What to try                                       |
| ----------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------- |
| The curriculum never moves on                   | The threshold is higher than the reward ever reaches   | Check the reward's chart, and lower the threshold |
| It moves on, and then the robot falls apart     | The step up is too big                                 | Make smaller steps, or let it move back down      |
| It races to the top in the first few iterations | The threshold is too low, or you're checking too often | Raise the threshold, and check less often         |
| The robot gets worse at the easy version        | It only practices the hardest level                    | Keep some of the easy version in the mix          |

## Next steps

- See all the ways to change a reward in the [Reward Manager](managers/reward.md#dynamic-reward-adjustment)
- Build terrain levels with the [Terrain Manager](managers/terrain.md)
- Run the [terrain curriculum example](https://github.com/jgillick/genesis-forge/tree/main/examples/terrain_curriculum)
