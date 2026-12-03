# Puck, the two-wheeled balancing robot

Train [Puck](https://github.com/t413/Puck) to drive around while following velocity, height, and roll commands.

![puck gif horizontal](https://t413.com/p/projects/puck/puck-horiz-small.gif)

Want one of your own? [Puck is open source](https://github.com/t413/Puck).

This example shows:

- ⚙️ Torque-driven actuators for the wheels
- ↪️ Attitude commands, to lean the body side to side (roll)
- 💥 Push events, to knock the robot around while it trains
- 🧭 An IMU sensor, placed where the real one sits on the robot
- 🪞 Symmetric PPO, so the robot learns left and right equally

## Torque-driven wheels

The legs use position control, like most legged robots. The wheels are different: a balancing robot catches itself by spinning its wheels faster or slower, which is really a question of how much torque to apply. So the wheel actions go straight to the motors as torques with the `TorqueActionManager`.

```python
self.wheel_actuators = ActuatorManager(
    self,
    joint_names=["wheel_.*"],
    default_pos=0.0,
    max_force=12.0,  # Cybergear peak torque, in Nm
)
self.wheel_actions = TorqueActionManager(
    self,
    scale=2.0,  # clipped to max_force
    actuator_manager=self.wheel_actuators,
)
```

## Attitude commands

The `AttitudeCommandManager` commands the body's pitch and roll. Puck only commands roll, so pitch is held at zero. Roll lets the robot lean into turns, or tip one side down to drive over a slope.

```python
self.attitude_command = AttitudeCommandManager(
    self,
    range={
        "pitch": (0.0, 0.0),
        "roll": (-math.radians(45.0), math.radians(45.0)),
    },
    resample_time_sec=4.0,
    level_probability=0.2,  # 20% of the time, hold the body level
)
```

The `command_tracking_attitude` reward then pays the robot for holding the commanded angle.

## Push events

A robot that has only ever balanced on a calm day falls over the first time something bumps into it. The `EventManager` shoves the robot every few seconds while it trains, so it learns to recover.

```python
self.event_manager = EventManager(
    self,
    cfg={
        "push": {
            "fn": events.push_force(
                entity_manager=self.robot_manager,
                force=(5.0, 20.0),  # newtons
            ),
            "interval_range_s": (3.0, 8.0),  # how often
            "duration_range_s": (0.1, 0.2),  # how long each push lasts
        },
    },
    debug_visualizer=True,  # draws an arrow for each push
)
```

Puck weighs about 3.9 kg, so the strongest push changes its speed by roughly `force * duration / mass`:

```
20 N × 0.2 s / 3.9 kg ≈ 1 m/s
```

## IMU sensor

The real robot measures its orientation and rotation with an IMU on its controller board. The simulated IMU should sit in the same place, since an IMU on top of the body feels more acceleration than one at the center when the robot rocks.

```python
self.imu = self.scene.add_sensor(
    gs.sensors.IMU(
        entity_idx=self.robot.idx,
        pos_offset=(0.0009, 0.0, 0.128),  # Center of the controller board, measured from the body's origin
        euler_offset=(0.0, 0.0, 0.0),
    )
)
```

This assumes the IMU chip is in the middle of the board, with the silkscreen X arrow pointing forward.

## Symmetric PPO

Puck is the same on the left and right, so anything it learns to do leaning left, it should be able to do leaning right. RSL-RL's symmetry option takes advantage of this. Every training sample is mirrored left to right and added to the batch, so the robot learns both sides at once, and doesn't end up favoring one.

The mirroring lives in [symmetry.py](./symmetry.py), and is turned on in the training config:

```python
"symmetry_cfg": {
    "data_augmentation_func": "symmetry:mirror_obs_actions",
    "use_data_augmentation": True,  # <~ add the mirrored samples to each batch
    "use_mirror_loss": False,
    "mirror_loss_coeff": 0.0,
},
```

For example, the legs swap sides, and the roll command flips its sign:

```python
# The (index, sign) of the original value each mirrored value comes from
ATTITUDE_COMMAND = [(0, 1), (1, -1)]  # (pitch, roll): pitch is kept, roll flips

# Order: flexor, hip, knee (right), then flexor, hip, knee (left)
LEGS = [(3, -1), (4, -1), (5, -1), (0, -1), (1, -1), (2, -1)]
```

The layouts in `symmetry.py` have to match the order of the observations and actions in `environment.py`. If you add, remove, or reorder one, update `symmetry.py` too.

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

## Gamepad control

You can use a game controller (Xbox, PlayStation, Nintendo Switch Pro, Logitech F310/F710, etc.) to control the robot in the trained policy yourself.

Simply connect your gamepad and run:

---

```shell
# With uv
uv run ./gamepad.py

# Without uv
python ./gamepad.py
```

The left stick controls moving and turning, and the right stick controls height and body roll. Have fun!

## Monitor training status

You can view the training progress with:

```shell
tensorboard --logdir ./logs/
```

## Training videos

Training also saves videos to `./logs/puck/videos`.
