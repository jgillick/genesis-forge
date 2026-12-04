# 💡 Building an Environment

Genesis Forge is a modular framework for RL robot environments, inspired by [Isaac Lab](https://github.com/isaac-sim/IsaacLab/tree/main),
and built on top of the awesome [Genesis Simulator](https://github.com/Genesis-Embodied-AI/Genesis/tree/main). The goal
is to provide the tools to get your training library up and running quickly, with less of the upfront boilerplate work, and a structure
that makes growing projects feel more manageable.

If you're new to reinforcement learning, read [How It Works](index.md) first. This page shows how an environment is put together.

## The shape of an environment

An environment is a class with two parts. `__init__` builds the simulated scene, and `config()` sets up the managers:

```python
import genesis as gs
from genesis_forge import ManagedEnvironment

class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50, max_episode_length_sec=20)

        # Build the scene: the simulator, the ground, and your robot
        self.scene = gs.Scene(show_viewer=not headless)
        self.terrain = self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(gs.morphs.URDF(file="my_robot.urdf"))

    def config(self):
        # Set up your managers
        self.actuator_manager = ActuatorManager(self, ...)
        PositionActionManager(self, ...)
        RewardManager(self, ...)
        TerminationManager(self, ...)
        ObservationManager(self, ...)
```

Your training script creates the environment and calls `env.build()`. From there, `ManagedEnvironment` runs the [training loop](index.md#the-training-loop) and calls each manager at the right time.

## Introduction to managers

The preferred way to use Genesis Forge is through its management architecture. A manager is a Python class dedicated to a very specific part
of your training program. There are managers for the reward system, actions, defining observations, etc. When you use managers, your main environment script becomes more of a flexible configuration center and should contain less logic.

Here's an example of defining the RewardManager:

```python
self.reward_manager = RewardManager(
    self,
    cfg={
        "base_height_target": {
            "weight": -50.0,
            "fn": rewards.base_height(target_height=0.3),
        },
        "linear_velocity_penalty": {
            "weight": -1.0,
            "fn": rewards.lin_vel_z_l2(),
        },
        "action_rate": {
            "weight": -0.005,
            "fn": rewards.action_rate_l2(),
        },
        "similar_to_default": {
            "weight": -0.1,
            "fn": rewards.dof_similar_to_default(
                actuator_manager=self.actuator_manager,
            ),
        },
    },
)
```

As you can see, this defines 4 rewards, and constructs the functions used to generate those rewards. This manager will also log the individual reward values to the `extras["episode"]` dict, for logging through frameworks like rsl_rl or skrl. If your environment uses curriculum learning, you can
dynamically change the reward configurations as the training program progresses.

For example, to adjust the weights:

```python
self.reward_manager.cfg["base_height_target"].weight = -25.0
self.reward_manager.cfg["similar_to_default"].weight = -0.05
```

The [Managers](managers/index.md) page lists every manager, and which ones to start with.

## Do I have to exclusively use managers?

Not at all. Managers should take some of the work out of your environment, however, you can still define build, step, and reset methods for functionality that is not contained inside the managers.

For example:

```python

class MyFirstEnv(ManagedEnvironment):
    # ...

    def config(self):
        """Configure all the managers that handle different aspects of the environment."""
        # ...

        RewardManager(
            self,
            logging_enabled=True,
            cfg={
                # Maintain target height
                "base_height": {
                    "weight": -50.0,
                    "fn": rewards.base_height(target_height=0.3),
                },
                # ...
            },
        )
        # ...

    def step(self, actions: torch.Tensor):
        # Hold the head servos still, since the policy doesn't control them
        self.head_servos.control_dofs_position(
            torch.zeros((self.num_envs, 2), device=gs.device)
        )
        return super().step(actions)

    def reset(self, envs_idx: torch.Tensor | list[int] | None = None):
        # Perform any curriculum adjustments
        self._curriculum(envs_idx)
        return super().reset(envs_idx)

    def _curriculum(self, envs_idx: torch.Tensor | Sequence[int] | None = None):
        # ... curriculum logic here ...
```

## Next Steps

- Learn what each [manager](managers/index.md) does, and which ones to start with
- Learn how to choose your rewards in [Designing Rewards](rewards.md)
- Watch your robot train with [Videos and Debug Visuals](recording.md)
- New here? Run the [Quick Start](quick_start.md) first, then work through the [Examples](examples.md)
- Review the [API Documentation](../api/index.md) for detailed manager configurations
