# 🎮 Gamepad Controllers

<video autoplay="" muted="" loop="" playsinline="" controls="" src="../media/gamepad.webm"></video>

Drive your trained policy with a game controller. It's a quick way to see how your robot handles the commands you choose, and not only the random ones from training. Most USB and Bluetooth controllers work, including Xbox, PlayStation and Nintendo Switch Pro.

You can see a full example in [examples/command_direction](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction).

<figure markdown="span">
  ![Logitech F710 game controller](../media/f710.webp){ width="350" }
  <figcaption>The Logitech F710, one of the many controllers that work</figcaption>
</figure>

## Installation

There's usually nothing to install (if you're on Linux, read the section below). Genesis Forge uses SDL2 for gamepad support, and its packages (`pysdl2` and `pysdl2-dll`) are installed along with genesis-forge.

### Linux

On Linux, your user needs permission to read gamepad devices. Most distributions handle this for you. If your controller isn't detected, add yourself to the `input` group:

```bash
sudo usermod -a -G input $USER
```

Then log out and back in.

## Usage

If you have one or more [command managers](managers/command.md) defined in your environment, you can connect the gamepad to them in your eval script.

For example, let's say you have both a velocity command and a target height command defined in your environment:

```python title="environment.py"

self.velocity_command = VelocityCommandManager(
    self,
    range={
        "lin_vel_x": [-1.0, 1.0],
        "lin_vel_y": [-1.0, 1.0],
        "ang_vel_z": [-1.0, 1.0],
    },
)
self.height_command = CommandManager(self, range=(0.2, 0.4))
```

Now let's create an eval script that uses the gamepad controller to set these values:

```python title="eval.py"

from genesis_forge.gamepads import Gamepad

# This is where the trained policy was saved
EXPERIMENT_DIR = "./logs/experiment"
TRAINED_MODEL = f"{EXPERIMENT_DIR}/model_100.pt"
[cfg] = pickle.load(open(f"{EXPERIMENT_DIR}/cfgs.pkl", "rb"))

# Initialize the genesis simulator
gs.init(logging_level="warning", backend=gs.gpu)

# Setup the environment
env = MyEnv(num_envs=1, headless=False)
env.build()

# Connect the gamepad
gamepad = Gamepad()
env.velocity_command.use_gamepad(
    gamepad, lin_vel_y_axis=0, lin_vel_x_axis=1, ang_vel_z_axis=2
)
env.height_command.use_gamepad(gamepad, range_axis=3)

# Setup policy runner
env = RslRlWrapper(env)
runner = OnPolicyRunner(env, cfg, EXPERIMENT_DIR, device=gs.device)
runner.load(TRAINED_MODEL)
policy = runner.get_inference_policy(device=gs.device)

obs, _ = env.reset()
with torch.no_grad():
    while True:
        actions = policy(obs)
        obs, _rews, _dones, _infos = env.step(actions)
```

This maps joystick axis 0 and 1 (left joystick) to the robot's Y and X movements, and axis 2 and 3 (right joystick) to rotation and height.

### Waiting for a connection

Creating a `Gamepad()` doesn't wait for a controller. If none is plugged in, your script keeps running, and every axis reads zero, so your robot just stands there as if the sticks were centered.

To make sure a controller is there before you start, call `wait_for_connection()`. It pauses your script until one is connected, or until the timeout runs out:

```python
gamepad = Gamepad()
if not gamepad.wait_for_connection(timeout=10.0):  # <~ False if 10 seconds pass with no controller
    raise RuntimeError("No gamepad connected")
```

A controller can also be unplugged, or run out of battery, while your script is running. The `connected` property tells you if it's still there:

```python
if not gamepad.connected:
    print("The gamepad was disconnected")
```

## Supported controllers

SDL2 supports a wide variety of game controllers:

- Xbox controllers (360, One, Series X/S)
- PlayStation controllers (DualShock 3, 4, DualSense)
- Nintendo Switch Pro Controller
- Logitech gamepads (F310, F710, etc.)
- Many other USB and Bluetooth controllers

Controllers are detected and mapped automatically when you connect them.

## Next steps

- Set up the commands your gamepad drives with the [Command Manager](managers/command.md)
- Record your driving with [Videos and Debug Visuals](recording.md)
- Take the policy to hardware with [Sim to Real](sim_to_real.md)
