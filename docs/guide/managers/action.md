# Action Manager

An action manager turns the numbers your policy outputs into commands for your robot's joints. It works with the [Actuator Manager](actuator.md), which sets up the joints themselves.

You can see a full example using the action manager in [examples/basic](https://github.com/jgillick/genesis-forge/tree/main/examples/basic).

There are four action managers, and the one you need depends on how your motors are controlled:

| Manager                                                                   | The policy outputs                              | Good for                                    |
| ------------------------------------------------------------------------- | ----------------------------------------------- | ------------------------------------------- |
| [`PositionActionManager`](#positionactionmanager)                         | A joint position, relative to an offset         | Legged robots. Start here.                  |
| [`PositionWithinLimitsActionManager`](#positionwithinlimitsactionmanager) | A joint position, anywhere in the joint's range | Joints that need their full range of motion |
| [`VelocityActionManager`](#velocityactionmanager)                         | A joint velocity                                | Wheels                                      |
| [`TorqueActionManager`](#torqueactionmanager)                             | A joint torque                                  | Balancing robots, and direct torque control |

## PositionActionManager

The most common action manager is `PositionActionManager`. This sets an unbounded action space (`+/-inf`) and the received actions are scaled to values relative to the defined offset.

```text
position = offset + scaling * action
```

By setting the offset to the default stable position (via `default_pos` and `use_default_offset` params), the policy will learn what is stable early, which can lead to faster convergence.

```python
from genesis_forge.managers import PositionActionManager, ActuatorManager

class MyEnv(ManagedEnvironment):
    def config(self):
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],      # Control all joints
            default_pos={            # Set a default stable position
                ".*_hip_joint": 0.0,
                ".*_thigh_joint": 0.8,
                ".*_calf_joint": -1.5,
            },
            kp=20, # PD controller positional gains
            kv=0.5, # PD controller velocity gains
        )
        self.action_manager = PositionActionManager(
            self,
            scale=0.25,              # Scale actions by 0.25
            use_default_offset=True, # Add default positions as offset
            actuator_manager=self.actuator_manager,
        )
```

### Scaling and offsets

Scale actions to appropriate ranges:

```python
# Uniform scaling
self.action_manager = PositionActionManager(
    self,
    scale=0.5,  # All actions multiplied by 0.5
)

# Per-joint scaling
self.action_manager = PositionActionManager(
    self,
    scale={
        ".*_hip_joint": 0.3,    # Hip joints have smaller range
        ".*_thigh_joint": 0.5,  # Thigh joints have medium range
        ".*_calf_joint": 0.7,   # Calf joints have larger range
    },
)
```

Control how actions are offset:

```python
# Option 1: Use default positions as offset
self.actuator_manager = ActuatorManager(
    self,
    default_pos={ # Set a default stable position
        ".*_hip_joint": 0.0,
        ".*_thigh_joint": 0.8,
        ".*_calf_joint": -1.5,
    },
    # ...
)
self.action_manager = PositionActionManager(
    self,
    use_default_offset=True,  # action = actuator_manager.default_pos + scale * raw_action
    actuator_manager=self.actuator_manager,
)

# Option 2: Use custom offset
self.action_manager = PositionActionManager(
    self,
    offset=0.2, # Apply this offset to all joints
    use_default_offset=False,
    # ...
)
```

## PositionWithinLimitsActionManager

This action manager is similar to PositionActionManager, but sets the action space range to `-1.0 - 1.0` and converts the received action from that range to an absolute position within the limits of your actuator. This is useful if you need your policy to use the full range of your actuators, however, it might take longer to learn the default stable position.

```python
from genesis_forge.managers import PositionWithinLimitsActionManager, ActuatorManager

self.actuator_manager = ActuatorManager(
    # ...
)
self.action_manager = PositionWithinLimitsActionManager(
    self,
    actuator_manager=self.actuator_manager,
)
```

## VelocityActionManager

For continuously-rotating joints, like wheels, use `VelocityActionManager` to set a target velocity for each controlled DOF.

```text
velocity = offset + scaling * action
```

Unlike `PositionActionManager`, there is no default offset, and the actions aren't clipped to the joint's limits, since a wheel that spins freely doesn't have any. You can limit the max velocity with the `clip` parameter.

```python
from genesis_forge.managers import VelocityActionManager, ActuatorManager

class MyEnv(ManagedEnvironment):
    def config(self):
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=["wheel1", "wheel2"],
            kv=5.0,
        )
        self.action_manager = VelocityActionManager(
            self,
            clip=(-16.0, 16.0), # The actuator's physical velocity range
            actuator_manager=self.actuator_manager,
        )
```

Scale, offset, and per-joint overrides work the same way as `PositionActionManager`:

```python
self.action_manager = VelocityActionManager(
    self,
    clip={
        "wheel1": (-16.0, 16.0),
        "wheel2": (-16.0, 16.0),
    },
    scale=5.0,   # All actions multiplied by 5.0
    offset=0.0,  # No offset by default
    actuator_manager=self.actuator_manager,
)
```

## TorqueActionManager

To command the motors' torque directly, use `TorqueActionManager`. The torques skip the PD controller entirely, so the actuator manager's `kp` and `kv` gains are unused for these joints.

```text
torque = offset + scaling * action
```

Without a `clip`, each joint's torque is clipped to the actuator manager's `max_force`. A joint `max_force` doesn't cover is clipped to the simulator's force range for it, which is the one from the robot's model file (URDF/MJCF) unless something else sets it, or left unbounded if nothing limits it. The clip is exported with the policy, so the robot bounds the commands the same way. Set `clip` explicitly when the policy should command less than the motor can deliver, such as a motor's continuous rating below its peak, or when `max_force` is randomized for domain randomization.

```python
from genesis_forge.managers import TorqueActionManager, ActuatorManager

class MyEnv(ManagedEnvironment):
    def config(self):
        self.actuator_manager = ActuatorManager(
            self,
            joint_names=[".*"],
            max_force=8.0,
        )
        self.action_manager = TorqueActionManager(
            self,
            clip=(-8.0, 8.0), # The absolute torque limit
            scale=4.0,
            actuator_manager=self.actuator_manager,
        )
```

## Action groups

Sometimes several joints should always move together, like the two wheels on one side of a four-wheeled car. Use `action_groups` to drive each group from a single action, so the policy has less to learn:

```python
self.action_manager = VelocityActionManager(
    self,
    action_groups=[
        ["TT_Motor-1_axel", "TT_Motor-2_axel"],  # right side
        ["TT_Motor-3_axel", "TT_Motor-4_axel"],  # left side
    ],
    actuator_manager=self.actuator_manager,
)
```

This policy outputs two actions for four motors. See the [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) for the full environment.

## Action latency

In most robots, there is some latency between when the action is received, and when it is acted upon by the actuator: sending the command, and waiting for the motor controller all take time. A policy trained with no latency expects an instant response, and on hardware that shows up as overshoot and oscillation. To roughly emulate this, you can set the `delay_step` parameter.

```python
self.action_manager = PositionActionManager(
    self,
    delay_step=1,  # Delay sending actions to actuators by one step (dt)
    scale=0.25,
    use_default_offset=True,
    actuator_manager=self.actuator_manager,
)
```

This parameter delays sending the actions to the actuators by a specific number of training steps. After a reset, the first action repeats until there's enough history for the delay.

### Randomizing the latency

Real latency also varies from step to step and from robot to robot, and a policy trained against one exact delay can overfit to that timing. For domain randomization, give `delay_step` a `(min, max)` range instead. Each parallel environment randomly draws its own delay from the inclusive range when the environment is built and reset, so the policy trains against the whole band of latencies.

```python
self.action_manager = PositionActionManager(
    self,
    delay_step=(0, 2),  # Each env is delayed by 0, 1 or 2 steps
    scale=0.25,
    use_default_offset=True,
    actuator_manager=self.actuator_manager,
)
```

This delay isn't part of the [deployment bundle](../deployment.md), since the real robot has its own latency.

## Get action information

```python
# Get the last actions sent to the robot
actions = self.action_manager.get_actions()

# Get the last raw action values, before they were converted to joint positions
actions = self.action_manager.raw_actions

# Get the number of controlled DOFs
num_actions = self.action_manager.num_actions

# Get the action space
action_space = self.action_manager.action_space
```

## Next steps

- Set up your joints with the [Actuator Manager](actuator.md)
- Define what the policy can sense with the [Observation Manager](observation.md)
- Get your policy ready for real hardware in [Sim to Real](../sim_to_real.md)
