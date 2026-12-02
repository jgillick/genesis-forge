This release adds a new debug visualizer for drawing arrows, arcs, spheres, and your own shapes on your robots. There's one small breaking change for custom events that draw debug visuals, so check the [UPGRADE.md](https://github.com/jgillick/genesis-forge/blob/v1.3.0/UPGRADE.md) if you have one.

# Debug visualizer

I'm really excited about this one. All of the built-in debug visuals (command arrows, contact points, pushes) are now drawn with a new debug visualizer, which you can use in your own managers and environments too:

```python
from genesis_forge.debug import DebugVisualizer

self.debug = DebugVisualizer(self)
self.goal_marker = self.debug.sphere(radius=0.05, color=(1.0, 0.0, 0.0, 1.0))

# Each step
self.goal_marker.update(self.goal_pos)  # <~ one row per environment
```

Each marker is drawn once and moved on every update, rather than drawn again every frame, so it's pretty light. You pass the same coordinates you get from `robot.get_pos()`, and the marker places itself in each environment. It works with Genesis 1.3 and newer, and is fastest on Genesis 1.5. See [the docs](https://docs.genesisforge.io/en/latest/guide/debug_visualizer.html) for more.

# Highlights

* New debug visualizer, with arrow, arc, sphere, frame, and custom mesh markers
* The attitude command manager can now show the commanded and actual tilt as two arrows (`debug_visualizer=True`)
* New `dof_torque_rate` reward, which penalizes the joint torque jumping between steps
* Round, high resolution debug arrows

# Breaking changes

* An event's `debug_draw` can now be called with an empty `envs_idx`. See the [upgrade guide](https://github.com/jgillick/genesis-forge/blob/v1.3.0/UPGRADE.md).

# Deprecated

These still work, with a warning, and will be removed in a future version:

* The `envs_idx` and `fps` settings in every `debug_visualizer_cfg`. Debug visuals are now drawn on every step, in every environment the scene renders. To show fewer, render fewer environments with `rendered_envs_idx` in the scene's `VisOptions`.
* `meshes.draw_debug_mesh` and `meshes.draw_debug_sphere`. Use a `MeshMarker` or `SphereMarker` from `genesis_forge.debug`.

# Other updates

* Contact visualizer: only contacts with a force above `force_threshold` are shown, and the `radius` setting now works
* Velocity command: the angular velocity arcs snap to one of 8 lengths in each direction
* Examples no longer set `envs_idx` in their debug visualizer configs
