# Debug Visualizer

The debug visualizer draws arrows, spheres, frames, and your own shapes on your robots, so you can see what your environment is doing. The built-in managers use it for their debug visuals, like the command arrows and contact points, and you can use it in your own managers and environments too. 

You can see the velocity command's markers in [examples/command_direction](https://github.com/jgillick/genesis-forge/tree/main/examples/command_direction).

!!! warning "Recording with a camera"

    The markers always appear in the interactive viewer, but a camera only renders them if it was created with `debug=True`:

    ```python
    self.camera = self.scene.add_camera(
        pos=(-2.5, -1.5, 1.0),
        lookat=(0.0, 0.0, 0.3),
        debug=True,  # <~ show the debug visuals
    )
    ```

!!! tip "Many environments"

    Markers are drawn in every environment the scene renders. To keep the viewer fast and uncluttered, render just a few environments by setting `rendered_envs_idx` on your scene:

    ```python
    self.scene = gs.Scene(
        vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),  # <~ only the first environment
        # ...
    )
    ```

## Basic usage

Create a `DebugVisualizer`, add markers to it, and update them each step:

```python
from genesis_forge.debug import DebugVisualizer

class MyEnv(ManagedEnvironment):
    def config(self):
        # ...
        # A goal 2 meters ahead of where each robot starts
        self.goal_pos = torch.zeros((self.num_envs, 3), device=gs.device)
        self.goal_pos[:, 0] = 2.0

        self.debug = DebugVisualizer(self)
        self.goal_marker = self.debug.sphere(radius=0.05, color=(1.0, 0.0, 0.0, 1.0))
        self.velocity_marker = self.debug.arrow(radius=0.01, color=(0.0, 0.0, 1.0, 1.0))

    def step(self, actions):
        result = super().step(actions)
        self.goal_marker.update(self.goal_pos)
        self.velocity_marker.update(self.robot.get_pos(), self.robot.get_vel())
        return result
```

Every `update` takes batched tensors, with the environment as the first dimension. For example, a position has shape `(num_envs, 3)`, the same as `robot.get_pos()`. The marker places each one in its own environment, so you don't need to add the environment offsets.

## Markers

### Arrow

![Arrow marker](../media/debug_markers/arrow.png){ width="360" }

An arrow starts at `pos` and points along `vec`, so its length shows the size of the value, like a velocity or a force.

```python
arrow = self.debug.arrow(radius=0.01, color=(1.0, 0.0, 0.0, 1.0))
arrow.update(pos, vec)  # <~ both shape (num_envs, 3)
```

### Sphere

![Sphere marker](../media/debug_markers/sphere.png){ width="360" }

A ball at `pos`, good for marking a point, like a goal or a contact.

```python
sphere = self.debug.sphere(radius=0.05, color=(0.0, 0.0, 1.0, 1.0))
sphere.update(pos)  # <~ shape (num_envs, 3)
```

### Arc

![Arc marker](../media/debug_markers/arc.png){ width="360" }

A flat arc with an arrowhead, around the vertical axis through `pos`. It's good for showing a turn, like a yaw rate. It sweeps `sweep` radians from `start_angle`, counter-clockwise for a positive sweep. A longer sweep than `max_sweep` is drawn at `max_sweep`.

```python
arc = self.debug.arc(radius=0.3, max_sweep=math.pi, color=(1.0, 0.5, 0.0, 1.0))
arc.update(pos, sweep, start_angle)  # <~ shapes (num_envs, 3), (num_envs,), (num_envs,)
```

### Coordinate frame

![Coordinate frame marker](../media/debug_markers/frame.png){ width="360" }

Red, green and blue axes along x, y and z, turned by `quat`. It's good for showing an orientation, like the robot's base.

```python
frame = self.debug.frame(axis_length=0.2)
frame.update(pos, quat)  # <~ shapes (num_envs, 3), (num_envs, 4)
```

### Your own shape

![Custom mesh marker](../media/debug_markers/mesh.png){ width="360" }

Any [trimesh](https://trimesh.org/) mesh, built around its origin and colored with its vertex colors. It's placed at `pos` and turned by `quat`:

```python
import trimesh

box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
box.visual = trimesh.visual.ColorVisuals(box, vertex_colors=(1.0, 1.0, 0.0, 1.0))
box_marker = self.debug.mesh(box)
box_marker.update(pos, quat)  # <~ shapes (num_envs, 3), (num_envs, 4)
```

## Hiding a marker

Pass `visible` to show a marker in only some environments. For example, hide the goal once it's been reached:

```python
self.goal_marker.update(self.goal_pos, visible=~self.goal_reached)
```

An arrow with a zero vector is hidden too. To hide every marker, turn the visualizer off with `self.debug.enabled = False`.

## Skipping the work when it's off

`update` does nothing while the visualizer is off. If a marker's values take some work to compute, check `should_draw()` first, so you skip that work too:

```python
if self.debug.should_draw():
    self.lean_marker.update(pos, self.compute_lean())
```

## Next steps

- Turn on the built-in debug visuals in [Videos and Debug Visuals](recording.md#debug-visuals)
- Draw your own events with the [Event Manager](managers/event.md)
- See every marker's settings in the [Debug Visualizer API](../api/other/debug.md)
