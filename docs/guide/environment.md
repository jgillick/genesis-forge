# 💡 Building an Environment

An environment is where your robot trains. It holds the simulated scene (the ground, your robot, and anything else in its world) and the managers that define the task. This page shows how one is put together.

If you're new to reinforcement learning, read [How It Works](index.md) first. You can see a complete environment in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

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

Your [training script](training.md) creates the environment and calls `env.build()`. From there, `ManagedEnvironment` runs the [training loop](index.md#the-training-loop) and calls each manager at the right time.

## Build the scene

The scene is built with the [Genesis Simulator](https://genesis-world.readthedocs.io/en/latest/), and everything in it is added in `__init__`. Here's the scene from the basic example, with the settings that matter most:

```python
def __init__(self, num_envs: int = 1, headless: bool = True):
    super().__init__(
        num_envs=num_envs,  # <~ how many robots train at once
        dt=1 / 50,  # <~ the policy acts 50 times a second
        max_episode_length_sec=20,  # <~ an episode times out after 20 seconds
    )

    self.scene = gs.Scene(
        show_viewer=not headless,
        # Give the simulator the same dt as above, so that one
        # simulator step is one policy step
        sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
        # Only show the first robot in the viewer and your videos.
        # Drawing thousands of them is slow
        vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
    )

    # The ground
    self.terrain = self.scene.add_entity(gs.morphs.Plane())

    # Your robot, from a URDF or MJCF file
    self.robot = self.scene.add_entity(
        gs.morphs.URDF(
            file="urdf/go2/urdf/go2.urdf",
            pos=(0.0, 0.0, 0.4),  # <~ start it just above the ground
        ),
    )
```

A few things to know:

- **`dt` is how often the policy acts.** Pick the rate your real robot's control loop will run at. See [Sim to Real](sim_to_real.md#match-your-robot) for why this matters.
- **You don't build the scene yourself.** Your training script calls `env.build()`, which builds the scene and then your managers.
- **Cameras and sensors go here too.** They need to be added before the scene is built. See [Videos and Debug Visuals](recording.md) and [Sensors](sensors.md).

If you're new to Genesis, the [Hello, Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/getting_started/hello_genesis.html) guide covers scenes and entities.

## Introduction to managers

The preferred way to use Genesis Forge is through its management architecture. A manager is a Python class dedicated to a very specific part of your training program. There are managers for the reward system, actions, defining observations, etc. When you use managers, your main environment script becomes more of a flexible configuration center and should contain less logic.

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

This defines 4 rewards, each with a weight and the function that calculates it. The manager also logs each reward's value to the `extras["episode"]` dict, so it shows up in your training charts. If your environment uses a [curriculum](curriculum.md), you can change these settings as training progresses.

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

## Next steps

- Train your environment with [Training and Evaluating](training.md)
- Learn what each [manager](managers/index.md) does, and which ones to start with
- Learn how to choose your rewards in [Designing Rewards](rewards.md)
- Watch your robot train with [Videos and Debug Visuals](recording.md)
- New here? Run the [Quick Start](quick_start.md) first, then work through the [Examples](examples.md)
- Review the [API Documentation](../api/index.md) for detailed manager configurations
