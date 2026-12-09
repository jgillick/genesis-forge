# Observation Manager

The Observation Manager defines what your policy can sense on each step. On a real robot, these are your sensor readings. It also handles scaling, clipping, noise, and history.

You can see a full example using the observation manager in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

## Basic usage

```python
from genesis_forge.managers import ObservationManager
from genesis_forge.mdp import observations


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
        "joint_forces": {
            "fn": observations.entity_dofs_force(
                actuator_manager=self.actuator_manager,
                clip_to_max_force=True,
            ),
        },
        "joint_positions": {  # Use a lambda for simple data returns
            "fn": lambda env: self.action_manager.get_dofs_position(),
        },
        "actions": {  # The policy's last actions
            "fn": observations.current_actions(),
        },
    },
)
```

## Scaling and normalization

### Why scale?

Neural networks learn best when their inputs are all roughly in the same range, around -1 to 1:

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

`clip` is a safety limit, and isn't meant to normalize your values. Set it several times wider than any value you'd see from a healthy simulation. That way it doesn't affect what the policy learns, and only catches the huge or infinite values from a simulation that has become unstable.

```python
"joint_velocities": {
    "fn": lambda env: self.action_manager.get_dofs_velocity(),
    "clip": (-100.0, 100.0),  # rad/s; a healthy robot stays well inside this
    "scale": 0.05,
},
```

This matters because it only takes one unstable environment, out of thousands, to break a training run. Its velocities come back as huge or infinite numbers, and a step later every environment's actions are `NaN`. Training then stops with an error that doesn't point back to the cause.

## Adding noise

No real sensor returns perfectly clean data, so add noise to your observations to prepare the policy for a real robot. See [Sim to Real](../sim_to_real.md#noise-creates-robustness) for more.

You can set the default noise value for all observations at the top of the config, which can be overridden in each config.

```python
ObservationManager(
    self,
    noise=0.1,  # set this value for all observations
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

## Observation history

Set `history_len` to give the policy the last few observations along with the current one. This helps it work out things a single reading can't show, like acceleration, and helps it adapt to delayed actions.

```python
ObservationManager(
    self,
    history_len=3,  # <~ the current observation, plus the two before it
    cfg={
        # ...
    },
)
```

The observation the policy receives is `history_len` times larger. The history starts as zeros at the beginning of each episode.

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
        "angle_velocity": {
            "fn": observations.entity_angular_velocity(entity=self.robot)
        },
        "linear_velocity": {
            "fn": observations.entity_linear_velocity(entity=self.robot)
        },
        "projected_gravity": {
            "fn": observations.entity_projected_gravity(entity=self.robot)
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
        "angle_velocity": {
            "fn": observations.entity_angular_velocity(entity=self.robot)
        },
        "linear_velocity": {
            "fn": observations.entity_linear_velocity(entity=self.robot)
        },
        "projected_gravity": {
            "fn": observations.entity_projected_gravity(entity=self.robot)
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

The [rsl_rl wrapper](../../api/wrappers/rsl_rl.md) will automatically route these to the RSL-RL algorithm. But be sure to set the `obs_groups` config properly:

```python
"obs_groups": {"actor": ["policy"], "critic": ["critic"]},
```

You can also give the critic more than one group. This saves you from repeating the policy's observations in the critic's config. The [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) puts only the extra values in a group named "privileged", and gives the critic both:

```python
"obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
```

## Next steps

- Decide which observations your real robot can provide in [Sim to Real](../sim_to_real.md#only-observe-what-you-can-sense)
- Score the robot with the [Reward Manager](reward.md)
- Browse every built-in observation in the [API reference](../../api/mdp/observations.md)
