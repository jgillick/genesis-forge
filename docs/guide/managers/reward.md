# Reward Manager

The Reward Manager scores your robot on every step. You give it a list of reward functions, each with a weight, and it adds them up and logs each one to tensorboard.

You can see a full example using the reward manager in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

This page covers how to configure rewards. For help deciding what your rewards should be, see [Designing Rewards](../rewards.md).

## Basic usage

```python
from genesis_forge.managers import RewardManager
from genesis_forge.mdp import rewards


class MyEnv(ManagedEnvironment):
    def config(self):
        RewardManager(
            self,
            cfg={
                "height": {
                    "weight": -1.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
                "flat_orientation": {
                    "fn": rewards.flat_orientation_l2(),
                    "weight": -1.0,
                },
            },
        )
```

## Reward configuration

Each reward config item requires:

- **fn**: A function that computes the reward
- **weight**: Multiplier for this component (can be negative for penalties)

```python
RewardManager(
    self,
    cfg={
        "height_tracking": {
            "weight": -10.0,  # Strong penalty for wrong height
            "fn": rewards.base_height(target_height=0.35),
        },
    },
)
```

A plain function paired with a **params** dict also works, and is how custom reward
functions that take no state can be written:

```python
def my_reward(env, target_height=0.3): ...


RewardManager(
    self,
    cfg={
        "custom": {
            "weight": -1.0,
            "fn": my_reward,
            "params": {"target_height": 0.35},
        },
    },
)
```

## Conditional rewards

Some rewards only make sense in certain situations, like rewarding steps only while the
robot is commanded to move. Add a `when` function to only apply a reward where it
returns True:

```python
from genesis_forge.mdp import rewards

RewardManager(
    self,
    cfg={
        "feet_air_time": {
            "weight": 1.0,
            "fn": rewards.feet_air_time(
                contact_manager=self.foot_contact_manager,
                time_threshold=0.5,
            ),
            "when": self.velocity_command.when_moving(),
        },
        "stopped_dof_velocity": {
            "weight": -0.01,
            "fn": rewards.dof_velocity_l2(actuator_manager=self.actuator_manager),
            "when": self.velocity_command.when_stopped(),
        },
    },
)
```

`when` takes an MDP function that returns a bool tensor of shape `(num_envs,)`, True
where the reward applies. The velocity command's `when_moving()` and `when_stopped()`
return ready-made ones. A plain function of the environment works too:

```python
"when": lambda env: self.skill_command.command[:, 0] == JUMP,  # <~ only while the jump skill is commanded
```

The reward function still runs every step, so stateful rewards stay up to date while
they are switched off.

!!! note "Logging"

    A conditional reward is logged as its mean while active, and its share of the episode as `Rewards Active / <name>`. Multiply them to compare it with other rewards.

## Robots that pitch or roll on purpose

The velocity rewards measure velocity in the robot's base frame by default, which tilts with the robot. If your robot leans on purpose, like a hexapod robot leaning while walking, part of its forward speed shows up as vertical speed, and `lin_vel_z_l2` penalizes it for walking.

Set `frame="heading"` to measure velocity in a frame that turns with the robot but stays level with the ground:

```python
"lin_vel_z": {
    "weight": -1.0,
    "fn": rewards.lin_vel_z_l2(frame="heading"),
},
"tracking_lin_vel": {
    "weight": 1.0,
    "fn": rewards.command_tracking_lin_vel(
        vel_cmd_manager=self.velocity_command,
        frame="heading",
    ),
},
```

This works with `lin_vel_z_l2`, `lin_vel_xy_l2`, `ang_vel_xy_l2`, `command_tracking_lin_vel`, and `command_tracking_ang_vel`.

`flat_orientation_l2` penalizes the tilt itself, so give it the pitch and roll to hold with an [AttitudeCommandManager](command.md#attitude-command-manager).

```python
RewardManager(
    self,
    cfg={
        "orientation": {
            "weight": -5.0,
            "fn": rewards.flat_orientation_l2(attitude_command=self.attitude_command),
        },
    },
)
```

## Built-in reward functions

Genesis Forge provides many common reward functions in [`genesis_forge.mdp.rewards`](../../api/mdp/rewards.md). Here are the ones you'll reach for most often:

| What you want                          | Functions                                                                                 |
| -------------------------------------- | ----------------------------------------------------------------------------------------- |
| Follow a command                       | `command_tracking_lin_vel`, `command_tracking_ang_vel`, `command_tracking_attitude`       |
| Hold the body at a height              | `base_height`, `base_height_exp`                                                          |
| Keep the body level and steady         | `flat_orientation_l2`, `lin_vel_z_l2`, `ang_vel_xy_l2`                                    |
| Smooth, gentle motor commands          | `action_rate_l2`, `dof_torque_l2`, `dof_acc_l2`, `electrical_power`, `torque_saturation`  |
| Stay near the default pose             | `dof_similar_to_default`                                                                  |
| Take good steps (with a contact manager) | `feet_air_time`, `feet_slide`, `has_contact`, `contact_force`                           |
| Reach a goal position                  | `position_progress`, `heading_progress`, `reached_goal`                                   |
| Stay alive                             | `is_alive`, `terminated`                                                                  |

A function ending in `_l2` returns a squared error, so it's meant to be a penalty with a negative weight. A function ending in `_exp` returns a value between 0 and 1, and is meant to be a reward with a positive weight.

## Custom reward functions

A custom reward function is defined as a simple dataclass with a `__call__` method that executes the reward calculation. The returned value should be a tensor (shape: `(num_envs,)`) with a `float` value for each environment.

```python
@dataclass(kw_only=True, eq=False)
class target_height_reward(MdpFn):
    """Reward for reaching a target height."""

    target_height: float = 0.3

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        base_pos = env.robot.get_pos()
        return torch.square(base_pos[:, 2] - self.target_height)
```

```python
RewardManager(
    self,
    cfg={
        "height": {
            "weight": -5.0,
            "fn": target_height_reward(target_height=0.3),
        },
    },
)
```

A simple reward can also be defined as a plain function or lambda:

```python
def stay_centered(env):
    """Reward for staying near origin."""
    distance = torch.norm(env.robot.get_pos()[:, :2], dim=1)
    return torch.exp(-distance)
```

```python
RewardManager(
    self,
    cfg={
        "stay_centered": {
            "fn": stay_centered,
            "weight": 0.5,
        },
        # Or as a one-liner lambda:
        "spin_penalty": {
            "fn": lambda env: torch.abs(env.robot.get_ang_vel()[:, 2]),
            "weight": -0.2,
        },
    },
)
```

## More complex reward functions

If your reward needs to do some processing on its parameters, or keep state between steps, define the `build` and/or `reset` methods. Create your buffers in `build`, not `__init__`, since `self.env` isn't available until then.

```python
@dataclass(kw_only=True, eq=False)
class survival_bonus(MdpFn):
    """Reward that grows the longer the robot has stayed alive this episode."""

    growth_rate: float = 0.01

    def build(self):
        self._alive_steps = torch.zeros(self.env.num_envs, device=gs.device)

    def reset(self, envs_idx):
        """Restart the count for episodes that just ended."""
        self._alive_steps[envs_idx] = 0.0

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        self._alive_steps += 1
        return self._alive_steps * self.growth_rate
```

```python
RewardManager(
    self,
    cfg={
        "survive_longer": {
            "weight": 1.0,
            "fn": survival_bonus(growth_rate=0.01),
        },
    },
)
```

## Dynamic reward adjustment

### Curriculum learning

Change rewards as training progresses with a [Curriculum Manager](../curriculum.md). Both the **weight** of a reward and the **params** of the reward function can change mid-training:

```python
class MyEnv(ManagedEnvironment):
    def config(self):
        height_reward_fn = rewards.base_height(target_height=0.3)
        self.reward_manager = RewardManager(
            self,
            cfg={
                "forward_vel": {
                    "weight": 1.0,
                    "fn": ...,
                },
                "upright": {
                    "weight": -1.5,
                    "fn": ...,
                },
                "height": {
                    "weight": -50.0,
                    "fn": height_reward_fn,
                },
            },
        )

        self.curriculum_manager = CurriculumManager(
            self,
            cfg={
                # Mid training: focus more on speed
                "forward_vel": {
                    "fn": curriculum.reward_weight(
                        reward="forward_vel", iterations={800: 2.0}
                    ),
                },
                "upright": {
                    "fn": curriculum.reward_weight(
                        reward="upright", iterations={800: -2.0}
                    ),
                },
                # Late training: ask the robot to stand taller
                "height": {
                    "fn": curriculum.fn_param(
                        target=height_reward_fn,
                        param="target_height",
                        iterations={2000: 0.35},
                    ),
                },
            },
        )
```

Each key in `iterations` is the training iteration to make the change at. The [Curriculum guide](../curriculum.md) shows how to set that up, and how to wait until the robot is ready before moving on.

### Changing a reward yourself

You can also change a reward from your own code, through its config item:

```python
self.reward_manager.cfg["upright"].weight = -2.0
self.reward_manager.cfg["height"].fn.target_height = 0.35
```

Assigning a param on the function re-runs its `build()`, so anything derived from that
param is recomputed. Changing several params at once should go through `update()` so the
function is rebuilt once rather than once per assignment:

```python
self.reward_manager.cfg["height"].fn.update(target_height=0.35, entity=self.robot)
```

`increment_param()` is a convenience for nudging a numeric param, with an optional limit:

```python
# Raise the target height by 0.01 each time, stopping at 0.4
self.reward_manager.cfg["height"].increment_param("target_height", 0.01, limit=0.4)
```

## Logging and analysis

By default, individual reward components are logged to the `episode` item in the extras/infos dict. For many RL frameworks, like RSL-RL and skrl, items there will automatically be logged to tensorboard, or a similar system. Rewards will be placed under the "Rewards" section.

Each reward is logged as its average per second over the episode, with its weight applied. This means you can compare the charts directly to see which rewards matter most to your robot. See [Read the numbers](../rewards.md#read-the-numbers) for an example.

<figure markdown="span">
  ![Example tensorboard reward logging](../../media/reward_tensorboard.png)
  <figcaption>Example tensorboard reward logging</figcaption>
</figure>

To disable logging, set `logging_enabled` to `False`. To change the extras dict key that reward items are logged to, set the `extras_logging_key` param on the [environment](../../api/environments/genesis.md).

## Next steps

- Learn how to choose and tune your rewards in [Designing Rewards](../rewards.md)
- End episodes with the [Termination Manager](termination.md)
- Browse every built-in reward in the [API reference](../../api/mdp/rewards.md)
