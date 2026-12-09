# Go2 - Domain Randomization

<img src="../../docs/media/examples/domain_randomization.gif" alt="The Go2 recovering from a random push" width="320" />

A common way to ensure a smoother [Sim2Real](https://medium.com/@sim30217/sim2real-fa835321342a) transition is using "domain randomization" during training. Which basically means adding noise to the environment, so that the robot adapts and learns a
more general and robust policy. Due to this noise, the robot can take longer to train and rewards might need more tuning to
encourage the desired behavior.

This builds on the [command_direction](../command_direction/) example, and introduces random noise in the following places:

- Actuator values (gains, default positions, damping, etc) - No actuator performs as perfect as the data sheet, so the policy learns to adapt.
- Encoder bias - Each joint reads a little off its true position, by a random amount that holds for the whole episode, the way a miscalibrated servo does.
- Foot friction, body mass and center of mass - Each environment gets its own slightly different robot, for the whole run.
- Action latency - actions are delivered to the robot between 0 - 2 steps after the policy provides them, to emulate system latency.
- Observations - No sensors return perfectly clean data.
- Robot mass - Makes the robot heavier or lighter on reset to change its balance and loading.
- Random pushes - Shoves the robot every 4 - 8 seconds, so it learns to recover.

The [EventManager](https://docs.genesisforge.io/en/latest/guide/managers/event.html) runs
most of this, in the mode that matches how often each thing should change: properties of
the robot itself go in `on_startup`, where they're sampled once and kept, and things that
should be different each episode go in `on_reset`.

Here are the relevant snippets:

```python
self.event_manager = EventManager(
    self,
    # Once, when the environment is built. Each environment keeps these for the whole
    # run, so the policy trains across a range of robots, not one.
    on_startup={
        # Scale how much grip each environment's feet have. Genesis merges the
        # Go2's foot links into the calf links.
        "foot_friction": {
            "fn": randomize.friction(
                entity=self.robot,
                link_names=".*_calf",
                ratio_range=(0.7, 1.3),
            ),
        },
        # Scale the body's mass
        "body_mass": {
            "fn": randomize.link_mass(
                entity=self.robot,
                link_names="base",
                scale_range=(0.9, 1.1),
            ),
        },
        # Move the body's center of mass by up to a centimetre on each axis
        "body_com": {
            "fn": randomize.link_com(
                entity=self.robot,
                link_names="base",
                offset_range=0.01,  # metres
            ),
        },
    },
    # Every time an episode starts
    on_reset={
        "position": {
            "fn": reset.position(
                entity=self.robot,
                position=INITIAL_BODY_POSITION,
                quat=INITIAL_QUAT,
                zero_velocity=True,
            ),
        },
        # Add/subtract a random amount of mass to the robot's body. Unlike the startup
        # randomizers above, this one is re-rolled per episode.
        "mass_randomization": {
            "fn": randomize.link_mass_shift(
                entity=self.robot,
                link_names="base",
                mass_range=(-0.5, 1.0),  # kg
                # Changing mass is slow, so change it at most once every 100 steps
                min_step_count_between_reset=100,
            ),
        },
    },
    # Push and twist the robot for 0.1-0.3 seconds, every 4-8 seconds
    on_interval={
        "push": {
            "fn": events.push_force(
                entity=self.robot,
                force=(80.0, 150.0),  # newtons
                torque=(5.0, 10.0),  # newton-meters, around a random axis
            ),
            "interval_range_s": (4.0, 8.0),
            "duration_range_s": (0.1, 0.3),
        },
    },
)

# Actuator settings with random noise
self.actuator_manager = ActuatorManager(
    self,
    joint_names=[".*"],
    default_pos={
        # Randomize the default positions by +/- 0.02 radians
        ".*_hip_joint": NoisyValue(0.0, 0.02),
        "FL_thigh_joint": NoisyValue(0.8, 0.02),
        "FR_thigh_joint": NoisyValue(0.8, 0.02),
        "RL_thigh_joint": NoisyValue(1.0, 0.02),
        "RR_thigh_joint": NoisyValue(1.0, 0.02),
        ".*_calf_joint": NoisyValue(-1.5, 0.02),
    },
    kp=NoisyValue(25, 1.0),  # +/- 1.0
    kv=NoisyValue(0.5, 0.05),  # +/- 0.05
    damping=NoisyValue(0.1, 0.025),  # +/- 0.025
    frictionloss=NoisyValue(0.1, 0.01),  # +/- 0.01
    armature=NoisyValue(0.01, 0.001),  # +/- 0.001
    # Each joint's encoder reads up to 0.02 radians off its true position,
    # drawn per episode so it holds steady for the whole of one.
    encoder_bias_noise=0.02,
)

# Delay each robot's actions by 0-2 steps, redrawn at each reset
self.action_manager = PositionActionManager(
    self,
    # ...
    delay_step=(0, 2),
)

# Add noise to the sensor observations
ObservationManager(
    self,
    history_len=3,  # history helps the policy adapt to delayed actions and infer acceleration
    cfg={
        # ...
        "angle_velocity": {
            "fn": observations.entity_angular_velocity(entity=self.robot),
            "noise": 0.1,  # IMU gyroscope noise (rad/s)
        },
        # ...
    },
)
```

## Training

### With [uv](https://docs.astral.sh/uv/) (recommended)

Training:

```shell
uv run ./train.py
```

Evaluation:

```shell
uv run ./eval.py
```

### Without uv:

Install dependencies

```shell
pip install -e ../../packages/genesis-forge "rsl-rl-lib~=5.0" tensorboard
```

Train:

```shell
python ./train.py
```

Evaluation:

```shell
python ./eval.py
```

## Monitor training status

You can view the training progress with:

```shell
tensorboard --logdir ./logs/
```

## Training videos

The Genesis Forge training environment will also save videos while training that can be viewed in `./logs/go2-randomization/videos`.
