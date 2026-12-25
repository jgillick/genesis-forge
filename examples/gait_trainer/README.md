# Go2 Locomotion Gait Learning

<img src="./gaits.gif" alt="" />

This example teaches the Go2 quadruped robot to move with different gaits using a method described by ["Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward Composition"](https://arxiv.org/pdf/2011.01387) (Siekmann et al., 2020), and adapted from the [Legged Gym "walk this way" environment](https://github.com/lupinjia/genesis_lr/blob/2b44e231007ae89c7f2189f6858240ffae3e28dc/legged_gym/envs/go2/go2_wtw/go2_wtw.py).

This is an advanced example, with multiple interesting parts:

- A custom command manager: [GaitCommandManager](./gait_command_manager.py)
- Curriculum learning
- Privileged critic observations and prior observation history
- Action manager delay, to emulate natural latency in the system

## How it works

The gait command manager is able to teach a variety of gaits by breaking down any gait into sequences of periodic phases (swing and stance), where:

- During swing phases, foot forces are penalized while velocities are allowed, encouraging the robot to lift its foot
- During stance phases, the opposite occurs

This leads to natural gait emergence without requiring reference trajectories or motion capture data.

### Configured Gaits

- **Trot**: Diagonal pairs of feet move together (FL/RR → FR/LR)
- **Pace**: A running gait where the left and right legs move together (FL/RL → FR/RR)
- **Pronk**: All four feet synchronized, with clear aerial phase (FL/FR/RL/RR)
- **Bound**: A hopping gait where the front and back legs move together (FL/FR → RL/RR)

### Curriculum learning

For a complex training program like this, it's best to set up a curriculum. This way the robot has the ability to learn one behavior before being expected to learn the rest. In this case, we start by only teaching the first gait. When the gait reward is high enough, we add another. This repeats until we've included all configured gaits. Further, until all the gaits are mastered, the newest gaits are trained on more environments than the previous gaits.

Similarly, we increment the minimum foot clearance and gait period target ranges as the robot's rewards hit target values.

You can see this in the `CurriculumManager` at the end of `config()` in `environment.py`. Each change waits until its reward reaches the target. After a change, the robot gets a few training iterations to learn the new gait before the curriculum checks again.

### Privileged Observations

In `environment.py`, you'll notice two `ObservationManager` blocks, with different names:

- `policy` - Observations for the "actor" policy.
- `critic` - Observations for the "critic" policy

This creates an asymmetrical observation system, where the critic receives more information than would be available to the trained model, which helps the value estimates become more accurate. This provides a better training signal for the actor, leading to faster and more stable policy learning.

In this case, we concatenate the policy observations with the critic observations in PPO config, in `train.py` with the following grouping config:

```python
{
    # ...
    "obs_groups": {
        "actor": ["policy"],
        "critic": ["policy", "critic"],
    },
}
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

The Genesis Forge training environment will also save videos while training that can be viewed in `./logs/go2-gait/videos`.

## Gamepad control

You can use a game controller (Xbox, PlayStation, Nintendo Switch Pro, Logitech F310/F710, etc.) to control the robot in the trained policy yourself.

Simply connect your gamepad and run:

****

```shell
# With uv
uv run ./gamepad.py

# Without uv
python ./gamepad.py
```

You should now be able to use the joysticks to control the Go2 robot.

