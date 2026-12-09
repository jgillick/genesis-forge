# MJCF Sites

Reads the `<site>` elements out of an MJCF model and gives you the numbers a Genesis sensor
needs to mount there. Genesis resolves sites at import and then discards them, so without
this you're transcribing positions out of the XML by hand, which is how an IMU ends up
quietly rotated 90 degrees.

```python
import genesis as gs
from genesis_forge import ManagedEnvironment
from genesis_forge.mjcf import mjcf_sites


class MyEnv(ManagedEnvironment):
    def config(self):
        self.robot = self.scene.add_entity(gs.morphs.MJCF(file="robot.xml"))

        # Where the <site name="imu"> in robot.xml sits on its link
        sites = mjcf_sites(self.robot)
        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                **sites["imu"].as_sensor_kwargs(),
                acc_noise=(0.01, 0.01, 0.01),
                delay=self.dt,
            )
        )
```

`as_sensor_kwargs()` fills in the four values a Genesis sensor places itself with:
`entity_idx`, `link_idx_local`, `pos_offset` and `euler_offset`.

!!! warning "Caution"

    Don't pass a rotated site's `euler_offset` to an IMU. Genesis applies it in the world
    frame, so the readings are right until the robot turns or tilts (see
    [Don't use `euler_offset` to rotate an IMU](../../guide/sensors.md#if-you-dont-want-to-change-your-model)).
    Put a `<body>` at the site's pose in your model and mount the IMU on that link instead,
    using the site's `pos` and `quat` as the body's.

    Most sites sit at their body's origin and come back with `euler_offset=(0.0, 0.0, 0.0)`,
    which is fine to pass along.

!!! warning "Caution"

    `as_sensor_kwargs()` raises for a site on a free-floating body with no joints. Genesis
    re-anchors that body when the scene is built, and the site's offsets no longer line up.
    Load it with `align=False`:

    ```python
    self.pod = self.scene.add_entity(gs.morphs.MJCF(file="pod.xml", align=False))
    ```

    A robot with joints keeps its frames either way, so this never comes up on a legged
    robot or an arm.

A site in the model's `<worldbody>` sits in the world rather than on the robot, so a sensor
there never moves. That's what you want for a camera or a raycaster watching from a fixed
point, and not what you want for an IMU. Only a fixed-base model keeps a `world` link to
mount it on.

## MJCF only

A URDF has no sites. Its closest equivalent is a massless fixed child link, which Genesis
imports as a real link, so read it off your robot directly:

```python
imu_link = robot.get_link("imu_link")
```

!!! warning "Caution"

    `merge_fixed_links` drops that link, and `get_link` then won't find it. Keep it by name:

    ```python
    robot = scene.add_entity(
        gs.morphs.URDF(
            file="robot.urdf",
            merge_fixed_links=True,
            links_to_keep=["imu_link"],
        )
    )
    ```

Given a URDF, `mjcf_sites` raises rather than returning an empty dict, which would read
like your robot has no sites.

::: genesis_forge.mjcf.mjcf_sites

::: genesis_forge.mjcf.Site

::: genesis_forge.mjcf.SensorPlacement
