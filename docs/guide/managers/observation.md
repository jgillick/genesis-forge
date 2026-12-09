# Observation Manager

The Observation Manager defines what your RL agent observes from the environment. It handles observation space creation, data collection, clipping, scaling, and noise injection for training robustness.

You can see a full example using the observation manager in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

## Basic usage

```python
from genesis_forge.managers import ObservationManager


class MyEnv(ManagedEnvironment):
    def config(self):
        ObservationManager(
            self,
            cfg={
                "projected_gravity": {
                    "fn": observations.entity_projected_gravity(),
                    "noise": 0.1,  # Add noise for robustness
                },
                "joint_positions": {
                    "fn": observations.entity_dofs_position(
                        actuator_manager=self.actuator_manager
                    ),
                },
                "joint_velocities": {
                    "fn": observations.entity_dofs_velocity(
                        actuator_manager=self.actuator_manager
                    ),
                    "scale": 0.05,  # Scale down velocities
                },
            },
        )
```

## Observation configuration

Each observation configuration dict can have:

- **fn**: Function that returns observation values
- **delay**: Steps of sensor latency to emulate (see [Sensor delay](#sensor-delay))
- **noise**: Random noise scale for training robustness, in the raw units `fn` returns
- **clip**: `(min, max)` bounds applied after noise
- **scale**: Multiplier to normalize values, applied last

The processing order is: delay -> noise -> clip -> scale.

```python
ObservationManager(
    self,
    cfg={
        "robot_velocity": {
            "fn": observations.entity_linear_velocity(),
            "noise": 0.025,  # ±0.025 m/s of raw sensor noise
            "scale": 2.0,  # then scale up small values for the policy
        },
        "contact_forces": {
            "fn": observations.entity_dofs_force(
                actuator_manager=self.actuator_manager,
                clip_to_max_force=True,
            ),
        },
        "actions": {  # Use lambda for simple data returns
            "fn": lambda env: self.action_manager.get_dofs_position(),
        },
    },
)
```

## Scaling and normalization

### Why scale?

Neural networks work best with inputs roughly in [-1, 1] range:

```python
# Without scaling: values vary wildly
"joint_velocity": {
    "fn": get_joint_vel,  # Returns values in [-100, 100]
}

# With scaling: normalized to reasonable range
"joint_velocity": {
    "fn": get_joint_vel,
    "scale": 0.01,  # Now in [-1, 1] range
}
```

### Common scaling values

- positions: `1.0` - Often already in radians
- velocities: `0.05`
- accelerations: `0.01`
- forces : `0.001` - Can be 1000s of N
- distances: `1.0` - Usually in meters
- angles: `1.0` - Already in radians

## Clipping

`clip` is a safety bound, not a normalizer. Set it several times wider than any value a healthy simulation produces, so it never shapes what the policy learns and only catches a simulation that has come apart
and sent absurd/infinite values.

```python
"joint_velocities": {
    "fn": lambda env: self.action_manager.get_dofs_velocity(),
    "clip": (-100.0, 100.0),  # rad/s; a healthy robot stays well inside this
    "scale": 0.05,
},
```

Why it matters: when one of thousands of parallel environments explodes numerically, its velocities come back as huge or infinite numbers, which corrupts your policy's observations. A step later, every environment's actions are NaN and training dies with an error that points nowhere near the cause.

## Adding noise

Add noise to observations for better Sim2Real robustness.

You can set the default noise value for all observations at the top of the config, which can be overridden in each config.

```python
ObservationManager(
    self,
    noise=0.1 # set this value for all observations
    cfg={
        "projected_gravity": {
            "fn": observations.entity_projected_gravity(),
        },
        "joint_positions": {
            "fn": observations.entity_dofs_position(
                actuator_manager=self.actuator_manager
            ),
            "noise": 0.1,  # supersedes the default setting
        },
        "joint_velocities": {
            "fn": observations.entity_dofs_velocity(
                actuator_manager=self.actuator_manager
            ),
        },
    },
)
```

### Different noise levels

Some observations are noisier in reality:

```python
cfg = {
    # Encoders are precise
    "joint_pos": {
        "fn": get_joint_pos,
        "noise": 0.001,  # Very little noise
    },
    # IMU is moderately noisy
    "orientation": {
        "fn": get_orientation,
        "noise": 0.05,
    },
    # Force sensors are very noisy
    "contact_forces": {
        "fn": get_forces,
        "noise": 0.2,
    },
}
```

## Sensor delay

Real sensors are a little behind. For example, most robots calculate joint velocity from the change in position, so it's a step behind the position reading. Use `delay` to train with the same lag:

```python
"joint_velocities": {
    "fn": observations.entity_dofs_velocity(
        actuator_manager=self.actuator_manager
    ),
    "delay": 1,  # The policy sees the previous step's velocity
    "scale": 0.05,
},
```

Like `delay_step` on the [action managers](action.md), you can pass a `(min, max)` range instead, and each environment picks its own delay at the start and after every reset:

```python
"projected_gravity": {
    "fn": observations.entity_projected_gravity(),
    "delay": (0, 1),  # Each env is delayed by 0 or 1 steps
},
```

After a reset, the first reading repeats until there's enough history for the delay, since zero might not be a value your sensor can read.

The delay isn't added to the [deployment bundle](../deployment.md), since it's just simulating the latency your real robot already has.

## Padding

If you train several policies for one robot, it's handy to give them all the same observation layout, so you can swap one policy for another on the robot without changing your control loop.

When an entry is only used by some of your tasks, hold its place with `observations.padding`, which fills it with zeros:

```python
ObservationManager(
    self,
    cfg={
        ...
        "head_cmd": {"fn": observations.padding(size=4)},  # This task doesn't use it
        "body_cmd": {"fn": self.body_command.observation},
    },
)
```

On your robot, the [deployment runtime](../deployment.md) fills padding with zeros for you, so you don't need to send anything for it.

## Custom observation functions

A custom observation function is defined as a simple dataclass with a `__call__` method which executes the observation.

```python
@dataclass(kw_only=True, eq=False)
class feet_in_contact(MdpFn):
    """
    Return the number of feet in contact with the ground with at least `threshold` force.
    """

    threshold: float = 1.0
    contact_manager: ContactManager = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        has_contact = self.contact_manager.contacts[:, :].norm(dim=-1) > self.threshold
        return has_contact.sum(dim=1)


...

ObservationManager(
    self,
    cfg={
        "foot_contact": {
            "fn": feet_in_contact(
                contact_manager=self.contact_manager,
                threshold=5.0,
            ),
        },
    },
)
```

## Asymmetrical observations (policy vs critic)

In some cases, you might want to have different observation sets for specific components of your algorithm. For example, in an actor-critic model, you might want to have a set of "privileged" observations specifically for the critic that the policy doesn't have access to.

By giving the critic privileged information (like ground truth contact forces or internal robot states), the value estimates can become more accurate. This provides a better training signal for the actor, leading to faster and more stable policy learning. The policy still learns to act based only on realistic sensor data, while the critic can make better value predictions.

To do this, just define the component name on the observation manager.

!!! tip "Important"
You must at least define a nameless, or "policy", observation set. This represents the observations that will be available to your policy during deployment (e.g., real sensor data).

```python
# Policy observations - what the robot can actually sense during deployment
ObservationManager(
    self,
    name="policy",
    noise=0.1,  # Add noise to simulate real sensor noise
    cfg={
        "velocity_cmd": {"fn": self.velocity_command.observation},
        "angle_velocity": {"fn": lambda env: self.robot_manager.get_angular_velocity()},
        "linear_velocity": {"fn": lambda env: self.robot_manager.get_linear_velocity()},
        "projected_gravity": {
            "fn": lambda env: self.robot_manager.get_projected_gravity()
        },
        "dof_position": {"fn": lambda env: self.action_manager.get_dofs_position()},
        "dof_velocity": {
            "fn": lambda env: self.action_manager.get_dofs_velocity(),
            "scale": 0.05,
        },
        "actions": {"fn": lambda env: self.action_manager.get_actions()},
    },
)

# Critic observations - includes privileged information for better value estimation
ObservationManager(
    self,
    name="critic",
    noise=0.0,  # Critic observations should not be noisy
    cfg={
        # Privileged observations (not available to policy at runtime)
        "foot_contact_force": {
            "fn": observations.contact_force(
                contact_manager=self.foot_contact_manager,
            ),
        },
        "dof_force": {
            "fn": lambda env: self.action_manager.get_dofs_force(),
            "scale": 0.1,
        },
        # Same observations as policy (for consistency)
        "velocity_cmd": {"fn": self.velocity_command.observation},
        "angle_velocity": {"fn": lambda env: self.robot_manager.get_angular_velocity()},
        "linear_velocity": {"fn": lambda env: self.robot_manager.get_linear_velocity()},
        "projected_gravity": {
            "fn": lambda env: self.robot_manager.get_projected_gravity()
        },
        "dof_position": {"fn": lambda env: self.action_manager.get_dofs_position()},
        "dof_velocity": {
            "fn": lambda env: self.action_manager.get_dofs_velocity(),
            "scale": 0.05,
        },
        "actions": {"fn": lambda env: self.action_manager.get_actions()},
    },
)
```

By default, the `policy` observation set will be returned as the main observations in the step function. However, all named sets will be set in a [TensorDict](https://docs.pytorch.org/tensordict/stable/index.html) and assigned to `extras["observations"]`.

```
obs, rewards, terminations, truncations, extras = env.step(actions)

print(obs) # <- Policy observations
print(extras["observations"]) # <- TensorDict with all observations
```

The [rsl_rl wrapper](project:/api/wrappers/rsl_rl.md) will automatically route these to the RSL_RL algorithm. But be sure to set the rsl_rl `obs_groups` config properly:

```
"obs_groups": {"policy": ["policy"], "critic": ["critic"]},
```
