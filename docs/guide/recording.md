# Videos and Debug Visuals

The training charts tell you how the numbers are changing. A video tells you what your robot is actually doing. This page shows how to record videos while you train, and how to draw debug visuals, like the commanded direction or where the feet touch the ground.

## Add a camera

Videos are recorded from a camera that you add to your scene. Assign it to `self.camera` in your environment's `__init__`:

```python
class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50, max_episode_length_sec=20)

        self.scene = gs.Scene(
            show_viewer=not headless,
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),  # <~ only draw the first environment
        )
        self.terrain = self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(gs.morphs.URDF(file="my_robot.urdf"))

        self.camera = self.scene.add_camera(
            pos=(-2.0, -1.5, 1.75),
            lookat=(0.0, 0.0, 0.0),
            res=(1280, 720),
            fov=40,
            env_idx=0,  # <~ the environment to watch
            debug=True,  # <~ show debug visuals in the video
        )
        self.camera.follow_entity(self.robot)  # <~ keep the robot in the frame
```

`rendered_envs_idx` is worth setting. Without it, every environment is drawn, and thousands of robots make for a slow and unreadable video.

## Record while you train

Wrap your environment in the `VideoWrapper` before you build it. This is how the [examples](examples.md) do it in their `train.py`:

```python
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

env = MyEnv(num_envs=4096, headless=True)

env = VideoWrapper(
    env,
    video_length_sec=10,
    out_dir="./logs/my-robot/videos",
)

env = RslRlWrapper(env)
env.build()
```

The videos are saved to `out_dir` as training runs, so you can watch the early ones while the later ones are still being recorded.

By default, the wrapper records often at the start of training and less often later on. It counts the episodes of the watched environment, and records episodes 1, 8, 27, 64 and so on, then every 1000th.

### Choose when to record

To record on your own schedule, pass one of these three triggers. Each is a function that returns `True` when a recording should start:

| Trigger             | Called with                | Called                               |
| ------------------- | -------------------------- | ------------------------------------ |
| `episode_trigger`   | The episode number         | At the start of every episode        |
| `step_trigger`      | The step number            | On every step                        |
| `iteration_trigger` | The training iteration     | At the start of every iteration      |

Training iterations are the easiest to line up with your charts. Your environment can't see your training loop, so tell it how many steps are in each iteration when you create it:

```python
env = MyEnv(
    num_envs=4096,
    # Each training iteration steps the environment this many times
    steps_per_iteration=train_cfg["num_steps_per_env"],
)
env = VideoWrapper(
    env,
    out_dir="./logs/my-robot/videos",
    iteration_trigger=lambda it: it % 50 == 0,  # <~ every 50 iterations
    wait_for_episode_start=True,  # <~ start each video at the beginning of an episode
)
env = RslRlWrapper(env)
env.build()
```

Your environment passes `steps_per_iteration` on to `super().__init__()`, as shown in [Tell it the training iteration](curriculum.md#tell-it-the-training-iteration). This is the same training iteration a curriculum uses, so the videos line up with its changes. When you [continue training](training.md#continue-training) from a checkpoint, set `env.iteration` too, so the video names pick up where the last run left off.

Each video is named for the count its trigger uses, like `50.mp4` for iteration 50.

### Record an evaluation

To record one video of a trained policy from start to finish, start on the first step and set no length:

```python
env = VideoWrapper(
    env,
    out_dir="./videos",
    step_trigger=lambda step: True,  # <~ start right away
    video_length_sec=None,  # <~ record until the environment is closed
    filename="eval.mp4",
)
env = RslRlWrapper(env)
env.build()

try:
    ...  # <~ your evaluation loop
finally:
    env.close()  # <~ saves the video
```

See the [VideoWrapper API](../api/wrappers/video.md) for all of the settings.

## Debug visuals

Several managers can draw what they're doing right in the scene. They're off by default.

!!! warning "Missing from your videos?"

    The viewer window always shows debug visuals, but a camera only shows them if it was created with `debug=True`. If they're in the viewer and not in your videos, this is why.

Turn each one on with `debug_visualizer=True`:

```python
self.velocity_command = VelocityCommandManager(
    self,
    range={"lin_vel_x": [-1.0, 1.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_z": [-1.0, 1.0]},
    debug_visualizer=True,
)
```

<video autoplay="" muted="" loop="" playsinline="" controls="" src="../media/cmd_velocity.mp4" style="width: 100%;"></video>

Here the green arrow is the commanded direction and the blue arrow is the direction the robot is actually moving. When they line up, the robot is following its command.

| What                                                                 | Turn it on with         | What it draws                                            |
| -------------------------------------------------------------------- | ----------------------- | -------------------------------------------------------- |
| [Velocity command](managers/command.md#debug-visualization)          | `debug_visualizer=True` | Arrows for the commanded and the actual velocity         |
| [Pose command](managers/command.md#visualizing-the-goal)             | `debug_visualizer=True` | A marker at each goal                                    |
| [Attitude command](managers/command.md#attitude-debug-visualization) | `debug_visualizer=True` | Arrows for the commanded and the actual tilt of the base |
| [Contacts](managers/contact.md#contact-visualization)                | `debug_visualizer=True` | A red ball wherever a contact happens                    |
| [Events](managers/event.md#debug-visualization)                      | `debug_visualizer=True` | An arrow for each push                                   |
| [Sensors](sensors.md#check-your-work)                                | `draw_debug=True`       | The sensor's readings, like an IMU's arrows              |

Each page linked above has the settings for its visuals, like colors and sizes.

To draw your own arrows, spheres and shapes, like a goal or a force, see the [Debug Visualizer](debug_visualizer.md) guide.

### Choose which environments are drawn

Debug visuals are drawn in the environments that your scene renders. Set these with `rendered_envs_idx`:

```python
self.scene = gs.Scene(
    vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),  # <~ only the first environment
    # ...
)
```

## Next steps

- Use your videos and charts together to tune your [rewards](rewards.md)
- Drive a trained policy yourself with a [gamepad](gamepad.md)
- Check where your [sensors](sensors.md#check-your-work) are mounted with their debug arrows
- Draw your own markers with the [Debug Visualizer](debug_visualizer.md)
