# 🌎 Sim to Real

A policy that walks well in the simulator can still fall over on the real robot. By default, the simulator is a perfect and predictable system: every motor does exactly what it's told, every sensor is exact, and nothing is ever late. Your real robot isn't like that, and the policy has only ever lived in the simulator.

This page is about building your environment so those differences matter less, and about bringing up the real robot safely.

The [deployment guide](deployment.md) covers the mechanics: exporting a bundle and running it on your robot. Read this page before you train the policy you plan to deploy.

!!! note "This is the hard part"

    Getting a robot to walk in simulation can take a weekend. Getting the same policy to work on hardware usually takes longer, and most of that time goes into the things on this page. That's normal.

## Where the simulator is wrong

The differences fall into three groups, and each one has its own fix:

| The difference                                                                    | The fix                                                             |
| --------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| **Sensors.** The simulator knows things your robot can't measure                  | [Only observe what you can sense](#only-observe-what-you-can-sense) |
| **Hardware.** Your motors and control loop have limits the simulator doesn't      | [Match your robot](#match-your-robot)                               |
| **Variation.** No real part is exact, and no two are the same                     | [Noise creates robustness](#noise-creates-robustness)                     |

## Only observe what you can sense

The simulator can tell you anything about the robot: how fast the body is moving, how high it is off the ground, how hard each foot is pressing down. Your real robot only knows what its sensors report. A policy that was trained with the body's height as an input will need that same input on the robot, and if there's no sensor for it, the policy can't run.

So when you create your observations, only give the policy the values it will receive on the real robot.

You don't have to throw the other values away. During training, a second neural network called the critic estimates how well the robot is doing, and that estimate helps the policy learn. The critic is only used in training, so you can safely give it everything the simulator knows directly. Put these "critic" observations in a separate, privileged observation group:

```python
# What the robot can sense
ObservationManager(
    self,
    name="policy",
    cfg={
        "velocity_cmd": {"fn": self.velocity_command.observation},
        "actions": {"fn": observations.current_actions()},
    },
)

# What only the simulator knows
ObservationManager(
    self,
    name="privileged",
    cfg={
        "linear_velocity": {
            "fn": lambda env: self.robot_manager.get_linear_velocity(),
        },
        "projected_gravity": {
            "fn": lambda env: self.robot_manager.get_projected_gravity(),
        },
    },
)
```

Then tell RSL-RL that the policy (the "actor") gets one group, and the critic gets both:

```python
"obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
```

This is from the [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot), where the car doesn't read any sensors at all. Its policy only sees the command and its own last actions. See [asymmetrical observations](managers/observation.md#asymmetrical-observations-policy-vs-critic) for more.

A few more things to check:

- **Body velocity is hard to measure.** `get_linear_velocity()` is exact in the simulator, and most small robots have no sensor for it. Either leave it out of the policy's observations, or plan for a state estimator on the robot.
- **Put simulated sensors where the real ones are.** An IMU on top of the body feels more acceleration than one at the center. The [Puck example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance) adds a simulated IMU at the same spot as the real controller board. See [Sensors](sensors.md) for how to add one.
- **Check the units, frame and sign of every sensor.** A wrong observation, like a gyro that reports degrees when the policy trained on radians, is the most common reason a deployed policy fails. The deployment guide has a section on [where each observation comes from](deployment.md#where-each-observation-comes-from).

## Match your robot

The policy learns what happens when it sends a command to a joint. If the real joint responds differently, or the command arrives at a different pace, everything it learned is a little off.

**Use your real limits.** Set `max_force` to what your motor can do, from its datasheet. Otherwise the policy will learn to rely on torque you don't have:

```python
self.wheel_actuators = ActuatorManager(
    self,
    joint_names=["wheel_.*"],
    default_pos=0.0,
    max_force=12.0,  # Cybergear peak torque, in Nm
)
```

**Check the direction of every motor.** A positive command needs to turn the joint the same way in the simulator as it does on the robot, and the joint's position needs to read the same way too. Test one motor at a time with a small command before you run a policy. If one is backwards, flip it in one place. The [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) has front motors that are mounted in reverse, and fixes it with a negative action scale:

```python
scale={
    "TT_Motor-1_axel": -MAX_WHEEL_VELOCITY,  # front right (reversed)
    "TT_Motor-2_axel": +MAX_WHEEL_VELOCITY,  # rear right
    # ...
},
```

**Use the same gains.** The `kp` and `kv` values in your `ActuatorManager` need to be the gains your motor controller runs on the robot. The exported bundle records them, so you can read them back on the robot.

**Use the same control rate.** The examples run at 50 steps per second, and your robot's control loop needs to run at that same rate, not faster or slower. The policy learned that each action is held for 0.02 seconds before the next one arrives, so a loop at a different rate changes what every action does. Your robot needs to be fast enough to read its sensors and run the policy within that time, and then wait out the rest of it. If your robot can't keep up, lower the rate in training with the environment's `dt`. See [match the control rate and gains](deployment.md#match-the-control-rate-and-gains).

**Keep the actions smooth.** A simulated motor will happily reverse direction 50 times a second. A real one gets hot, and its gearbox wears out. These penalties all help, and the Go2 examples use the first one:

- `rewards.action_rate_l2()` penalizes actions that change a lot from one step to the next
- `rewards.dof_torque_l2()` penalizes high torque
- `rewards.torque_saturation()` penalizes running the motors at their limit
- `rewards.electrical_power()` penalizes the estimated power use

## Noise creates robustness

Nothing on a real robot is as exact as it is in the simulator. A motor never gives exactly its rated torque, and two of the same motor will perform a little differently. Sensors are noisy, batteries sag, and gears wear. If the policy trains on one perfect robot, it learns to depend on details that won't be true on yours.

The fix is to add noise to the simulator, which is called domain randomization. Every simulated robot gets slightly different values, so the policy has to learn to adapt to hardware that varies. Your real robot then looks like one more variation.

The [domain randomization example](https://github.com/jgillick/genesis-forge/tree/main/examples/domain_randomization) uses all of these.

**Motor values.** Wrap a value in `NoisyValue` and each robot will get that number, with a little random variation, plus or minus:

```python
from genesis_forge.managers.actuator import NoisyValue

self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    kp=NoisyValue(25, 1.0),  # 25, +/- 1.0
    kv=NoisyValue(0.5, 0.05),
    damping=NoisyValue(0.5, 0.05),
    frictionloss=NoisyValue(0.1, 0.01),
    armature=NoisyValue(0.01, 0.001),
    # ...
)
```

**Latency.** On a real robot, an action takes time to reach the motors. Delay the actions by a random number of steps:

```python
self.action_manager = PositionActionManager(
    self,
    delay_step=(0, 2),  # <~ each robot is delayed by 0-2 steps
    # ...
)
```

**Sensor noise.** No sensor returns clean data. Add noise to the observations that come from your sensors, like the joint positions from your motor encoders:

```python
ObservationManager(
    self,
    cfg={
        "dof_position": {
            "fn": lambda env: self.action_manager.get_dofs_position(),
            "noise": 0.01,  # <~ +/- 0.01 radians
        },
        # ...
    },
)
```

A simulated IMU has its own noise settings. Set them when you add the sensor, using the values from your IMU's datasheet:

```python
self.imu = self.scene.add_sensor(
    gs.sensors.IMU(
        entity_idx=self.robot.idx,
        acc_noise=(0.1, 0.1, 0.1),  # <~ accelerometer noise for x, y, z (m/s²)
        gyro_noise=(0.01, 0.01, 0.01),  # <~ gyroscope noise for x, y, z (rad/s)
    )
)
```

```python
"imu": {
    "fn": observations.read_imu(imu=self.imu),
},
```

The IMU sensor also has `acc_bias`, `gyro_bias`, `acc_random_walk` and `gyro_random_walk` settings, for an offset and for drift. See [Sensors](sensors.md#make-it-behave-like-the-real-one) for the full list.

**Mass.** Make the body heavier or lighter on each reset. This covers a different battery, a payload, or a CAD model that doesn't match what you built:

```python
self.robot_manager = EntityManager(
    self,
    entity=self.robot,
    on_reset={
        "mass_randomization": {
            "fn": reset.randomize_link_mass_shift(
                link_name="base",
                mass_range=(-0.5, 1.0),  # kg
                min_step_count_between_reset=100,
            ),
        },
    },
)
```

!!! note "Batch settings"

    For Genesis 1.4 and newer, randomizing the mass only works when the scene is built with `batch_links_info=True`. Randomizing `armature` needs `batch_dofs_info=True`. Both can slow down the simulation, so only turn on what you use:

    ```python
    self.scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True,  # <~ for randomize_link_mass_shift
            batch_dofs_info=True,  # <~ for armature randomization
        ),
        # ...
    )
    ```

**Pushes.** Shove the robot every few seconds, so it learns to recover. See the [Event Manager](managers/event.md):

```python
self.event_manager = EventManager(
    self,
    cfg={
        "push": {
            "fn": events.push_force(
                entity_manager=self.robot_manager,
                force=(5.0, 20.0),  # newtons
            ),
            "interval_range_s": (3.0, 8.0),
            "duration_range_s": (0.1, 0.2),
        },
    },
)
```

### How much to randomize

- **Get it working without randomization first.** If the robot can't learn the task in a clean simulator, noise will only make it harder to see why.
- **Add one kind at a time.** This is the same rule as [tuning rewards](rewards.md#change-one-thing-at-a-time). If training falls apart, you'll know what caused it.
- **Set the range from your real robot.** Measure the value if you can, and randomize around it by how unsure you are. A range that's too wide makes the policy slow and cautious.
- **Expect to retune.** Training takes longer with randomization, and your reward weights might need to change.

## Before you power it on

A policy that behaved in simulation can still do something violent on a real floor. Go through these before the first run:

1. **Try the policy in the simulator with a [gamepad](gamepad.md).** Drive it through every command you plan to send on the robot, including stopping and reversing.
2. **Export the bundle.** The export checks that the robot-side code produces the same joint targets as training, and won't write the bundle if they disagree.
3. **Check your sensors with the motors off.** Print the observations while you move the robot by hand. With the robot sitting level, the gravity vector should point straight down, and the joint positions should match the pose you see.
4. **Have a way to cut the power quickly.** An emergency stop (e-stop) button on the motor power is best, and it should be within reach before the policy starts. Don't rely on stopping your program, since a robot that's thrashing around is hard to get to.
5. **Put the robot on a stand**, with its feet or wheels off the ground.
6. **Limit what the motors can do** in your motor controller, for the first few runs.

The deployment guide's [first run](deployment.md#the-first-run) section has more.

## When it doesn't match the simulator

Start with the [deployment troubleshooting list](deployment.md#troubleshooting). Most problems on the first day are a wrong observation, the wrong control rate, or the wrong gains, and none of them are the policy's fault.

When the wiring is right and the robot still behaves differently, look at how it's different:

| What you see                                    | Where to look                                                                                         |
| ----------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| It shakes or buzzes                             | The gains don't match training, or there's more latency than you trained for. Raise `delay_step`.     |
| It's weaker or slower than in the simulator     | `max_force` is higher than your real motors can give. Lower it and train again.                       |
| It drifts or leans to one side                  | A sensor offset, or a joint's zero position is off. Check the observations with the robot at rest.    |
| It works on the stand, and falls on the floor   | The mass or friction is off. Widen the mass range, and add pushes.                                    |
| It works at first, and gets worse over time     | The motors are heating up, or the battery is sagging. Add the torque and power penalties.             |

Then go back to the simulator, change one thing, and train again. Every trip to the real robot tells you one more thing the simulator had wrong.

## Next Steps

- Follow the [deployment guide](deployment.md) to export your policy and run it on your robot
- See the [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot), which goes from training to a Raspberry Pi
- See [Puck](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance), an open-source balancing robot trained with pushes and a simulated IMU
