# Meshes

Trimesh builders for drawing custom debug visuals with the [debug visualizer](../../guide/debug_visualizer.md).
If you just need an arrow or an arc, use an `ArrowMarker` or `ArcMarker`, which build these
meshes for you. Use the builders below when you want to make a shape of your own.

`arrow_mesh` builds a round arrow, and `flat_arc_arrow_mesh` builds a thin extruded arc
that reads clearly from above. Build them around the origin, and a `MeshMarker` draws a
copy on each robot:

```python
from genesis_forge.debug import MeshMarker
from genesis_forge.meshes import flat_arc_arrow_mesh

mesh = flat_arc_arrow_mesh(
    pos=(0.0, 0.0, 0.0),
    radius=0.3,
    sweep=1.0,
    width=0.03,
    thickness=0.003,
    color=(0.0, 0.5, 0.0, 1.0),
)
arc = MeshMarker(env, mesh)
arc.update(robot.get_pos())
```

Debug visuals always appear in the interactive viewer, but a camera only renders them if it was
created with `scene.add_camera(..., debug=True)`.

::: genesis_forge.meshes
