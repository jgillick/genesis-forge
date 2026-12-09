# Actuator Manager

The Actuator Manager sets up your robot's joints: their gains, default positions, force limits, and physical properties like damping. It's used together with an [Action Manager](action.md), which sends the policy's commands to those joints.

You can see a full example using the actuator manager in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

## Basic setup

The simplest way to use the ActuatorManager is to configure it with basic PD controller gains:

```python
from genesis_forge import ManagedEnvironment
from genesis_forge.managers import ActuatorManager, PositionActionManager


class MyEnv(ManagedEnvironment):
    def config(self):
        # Configure actuators
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],  # Control all joints
            default_pos={  # Default position for all joints.
                ".*_hip_joint": 0.0,
                ".*_thigh_joint": 0.8,
                ".*_calf_joint": -1.5,
            },
            kp=20,  # Proportional gain (stiffness)
            kv=0.5,  # Derivative gain (damping)
        )

        # Use with action manager
        self.action_manager = PositionActionManager(
            self,
            actuator_manager=self.actuator_manager,
            # ... other settings ...
        )
```

## Joint selection

You first need to tell the actuator manager which joints will be controlled, as actuators, by it.
Set `joint_names` to either a single regex pattern, a list of joint names, or a list of regex patterns.

```python
# Control all joints
self.actuator_manager = ActuatorManager(
    self,
    joint_names=".*",
)

# Control specific joints by name pattern
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[
        "FL_.*_joint",  # All front-left joints
        "FR_.*_joint",  # All front-right joints
        "RL_.*_joint",  # All rear-left joints
        "RR_.*_joint",  # All rear-right joints
    ],
)

# Control specific joints by exact name
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
    ],
)
```

## Default positions

Set default positions for joints that will be applied during environment reset.
These generally create a stable initial position for the robot. Similar to the `joint_names`
parameter, these can be regular expressions or exact names.

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    default_pos={
        ".*_hip_joint": 0.0,
        ".*_thigh_joint": 0.8,
        ".*_calf_joint": -1.5,
    },
    kp=20,
    kv=0.5,
)
```

You can also set different default positions per leg:

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    default_pos={
        ".*_hip_joint": 0.0,
        "FL_thigh_joint": 0.8,
        "FR_thigh_joint": 0.8,
        "RL_thigh_joint": 1.0,  # Rear legs slightly different
        "RR_thigh_joint": 1.0,
        ".*_calf_joint": -1.5,
    },
    kp=20,
    kv=0.5,
)
```

## PD controller gains

Configure proportional (kp) and derivative (kv) gains for the PD controller:

```python
# Uniform gains for all joints
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp=20,  # Positional gains
    kv=0.5,  # Velocity gains
)

# Per-joint gains
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp={
        ".*_hip_joint": 30,
        ".*_thigh_joint": 20,
        ".*_calf_joint": 20,
    },
    kv={
        ".*_hip_joint": 1.0,
        ".*_thigh_joint": 0.5,
        ".*_calf_joint": 0.5,
    },
)
```

## Force limits

Constrain the maximum force that actuators can apply:

```python
# Uniform force limit
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    max_force=8.0,  # +/- 8.0 Nm
    kp=20,
    kv=0.5,
)

# Per-joint force limits
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    max_force={
        ".*_hip_joint": 10.0,
        ".*_thigh_joint": 8.0,
        ".*_calf_joint": 6.0,
    },
    kp=20,
    kv=0.5,
)

# Asymmetric force limits (min, max)
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    max_force={
        ".*_hip_joint": (-12.0, 10.0),  # Different limits for each direction
        ".*_thigh_joint": (-8.0, 8.0),
        ".*_calf_joint": (-6.0, 6.0),
    },
    kp=20,
    kv=0.5,
)
```

## Setting a value for only some joints

A per-joint dict doesn't need to cover every joint. The manager only sets a value on the joints the dict matches. The other joints keep the simulator's value, which usually comes from the robot's model file (URDF/MJCF):

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp={".*_hip_joint": 25.0},  # thigh and calf joints keep the model's kp
    max_force={
        ".*_calf_joint": 6.0
    },  # hip and thigh joints keep the model's force range
)
```

The deployment bundle records the value each joint trained with, including the simulator's value for joints the dict leaves out. A value with no limit at all, such as a force range the model doesn't set, is written as `null`.

`default_pos` is the exception: a joint it doesn't cover resets to 0.

## Physical properties

Set physical properties like damping, stiffness, friction loss, and armature, to match your real actuators. See [Sim to Real](../sim_to_real.md#match-your-robot) for why this matters.

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp=20,
    kv=0.5,
    damping=0.1,  # Joint damping
    stiffness=100,  # Joint stiffness
    frictionloss=0.01,  # Friction loss
    armature=0.01,  # Rotor inertia
)
```

These can also be set per-joint using dictionary patterns:

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp=20,
    kv=0.5,
    damping={
        ".*_hip_joint": 0.2,
        ".*_thigh_joint": 0.1,
        ".*_calf_joint": 0.1,
    },
)
```

## Domain randomization

Add domain randomization to any actuator value using `NoisyValue`.

```python
from genesis_forge.managers import ActuatorManager
from genesis_forge.managers.actuator import NoisyValue

self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp=NoisyValue(20, noise=0.02),  # 20 +/- 0.02
    kv=NoisyValue(0.5, noise=0.01),  # 0.5 +/- 0.01
    max_force=NoisyValue(8.0, noise=0.05),  # 8.0 +/- 0.05
)
```

The noise value has a base number, and the noise to add to it. For example:

```python
NoisyValue(20, noise=0.5)
```

In this case, the base value is `20` and random noise will be added to it in the range of `-0.5` to `+0.5`.
The noise is randomized across each joint at environment reset.

!!! note "Randomizing armature"

    Randomizing `armature` only works when the scene is built with `batch_dofs_info=True`:

    ```python
    self.scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(batch_dofs_info=True),
        # ...
    )
    ```

### Encoder bias

A real servo's encoder rarely reads exactly zero at its true zero, so the position your
policy trains on is never quite the position the joint is in. `encoder_bias_noise` says
how far off it may be, in radians (+/-). At each reset, an environment gets a new
offset per joint for that episode. The offset is added to the position the policy
observes, then subtracted again from the target before it reaches the actuators. So the
joint settles where its _biased_ reading matches the target, which is what a real robot
with a miscalibrated encoder does:

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    # Each joint of each environment is off by up to 0.02 radians
    encoder_bias_noise=0.02,
)
```

!!! warning "Caution"

    Give your joint position observation the actuator manager, not the entity:

    ```python
    "dof_position": {
        "fn": observations.entity_dofs_position(
            actuator_manager=self.actuator_manager
        ),
    },
    ```

    If you don't set actuator_manager, the policy will not see the bias noise adjusted position, which will defeat the purpose of using it.

Use a pattern dict to give different joints different amounts. Joints you leave out
have no bias:

```python
encoder_bias_noise = {
    ".*_hip_joint": 0.01,
    ".*_knee_joint": 0.03,
}
```

To get the unbiased actuator positions, for a reward or privileged critic observation:

```python
pos = self.actuator_manager.get_dofs_position(biased=False)
```

!!! warning "Caution"

    The target is clipped in the coordinates the policy sees, and the bias comes off
    afterwards. So the angle a joint is commanded to can sit outside the clip by as much
    as the bias, and outside the joint's real limits when `soft_limit_scale_factor` is
    left at `1.0`. Leave a margin wider than the bias you randomize:

    ```python
    PositionActionManager(self, soft_limit_scale_factor=0.9, ...)
    ```

    Your whole control loop is in measured coordinates, the same as on your robot, where
    nothing after the encoder knows the true angle.

## Accessing joint information

The ActuatorManager provides several methods to access joint states:

### Get joint information

```python
# Get joint properties
num_dofs = self.actuator_manager.num_dofs
dof_names = self.actuator_manager.dofs_names
dof_indices = self.actuator_manager.dofs_idx
default_positions = self.actuator_manager.default_dofs_pos
```

### Get current joint states

```python
# In your observation or reward functions
positions = self.actuator_manager.get_dofs_position()
velocities = self.actuator_manager.get_dofs_velocity()
forces = self.actuator_manager.get_dofs_force()

# Add noise for training robustness
noisy_pos = self.actuator_manager.get_dofs_position(noise=0.01)
noisy_vel = self.actuator_manager.get_dofs_velocity(noise=0.02)
```

### Set joint states

```python
# Set joint positions directly
positions = torch.zeros((self.num_envs, self.actuator_manager.num_dofs))
self.actuator_manager.set_dofs_position(positions)

# Control joint positions (PD controller)
target_positions = torch.zeros((self.num_envs, self.actuator_manager.num_dofs))
self.actuator_manager.control_dofs_position(target_positions)
```

## Next steps

- Send the policy's commands to your joints with an [Action Manager](action.md)
- Match your real motors and add noise in [Sim to Real](../sim_to_real.md)
- Log motor torque and power with a [Monitor](monitor.md)
