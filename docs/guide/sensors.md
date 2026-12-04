# 📡 Sensors

By default, your observations read exact values straight from the simulator. A real robot can't do that. It has sensors, and each one measures from a specific spot on the body, with some noise and a small delay. This page shows how to add the same sensors to your simulated robot and read them in your observations.

The sensors come from the [Genesis Simulator](https://genesis-world.readthedocs.io/en/latest/), and Genesis Forge has observation functions for reading them.

!!! warning "Sensors aren't loaded from your robot's model file"

    Genesis doesn't create sensors from your robot's URDF or MJCF file. Even if your model has `<sensor>` or `<site>` elements, they will not be loaded. You need to add each one in your environment's code.

## Do I need a sensor?

Not to get started. Most of the examples read the robot's state directly:

```python
"angle_velocity": {
    "fn": lambda env: self.robot_manager.get_angular_velocity(),
},
```

This is the simplest way to get a robot training. Add sensors when you're getting ready for a real robot, so the policy trains on the same kind of readings it will get there. See [Sim to Real](sim_to_real.md#only-observe-what-you-can-sense) for more.

## Add an IMU

An IMU measures linear acceleration (accelerometer) and angular velocity (gyroscope). Add it in your environment's `__init__`, after the robot. Sensors must be added before the scene is built:

```python
class MyEnv(ManagedEnvironment):
    def __init__(self, num_envs: int = 1, headless: bool = True):
        super().__init__(num_envs=num_envs, dt=1 / 50, max_episode_length_sec=20)

        self.scene = gs.Scene(show_viewer=not headless)
        self.terrain = self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(gs.morphs.URDF(file="my_robot.urdf"))

        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                entity_idx=self.robot.idx,
                link_idx_local=self.robot.get_link("base").idx_local,  # <~ the link it's mounted on
                pos_offset=(0.0, 0.0, 0.05),  # <~ where it sits on that link (meters)
            )
        )
```

Where the sensor sits and which way it faces both change what it reads, so the next section covers how to get them right.

## Put it where the real one is

An IMU on top of the body feels more acceleration than one at the center when the robot rocks, and an IMU mounted sideways reports its readings on different axes. The simulated sensor needs to match the real one in both ways, or the policy will train on readings your robot never produces.

Two settings control this:

| Setting          | What it means                                                                               |
| ---------------- | ------------------------------------------------------------------------------------------- |
| `link_idx_local` | The link the sensor is fixed to. If you leave it out, the robot's first link is used        |
| `pos_offset`     | The distance from that link's origin to the sensor, in meters, along the link's own axes    |

!!! note "The link's origin isn't the middle of the part"

    `pos_offset` is measured from the link's origin, which is the zero point of that link in your model file. For the base link this is usually near the center of the body, but for other links it's where the joint connects the link to its parent. Don't measure from the surface or the center of the part.

### If your model has a link for the sensor

This is the easiest way, and it works for both URDF and MJCF files. The link holds the sensor's position and rotation, so you don't need any offsets.

Many URDF files already have a link for the IMU, attached to the body with a fixed joint. This is the one in the Go2's URDF:

```xml
<joint name="imu_joint" type="fixed">
  <origin xyz="-0.02557 0 0.04232" rpy="0 0 0" />
  <parent link="base" />
  <child link="imu" />
</joint>
```

By default, Genesis merges links with fixed joints into their parent to make the simulation faster, so `get_link("imu")` fails with "Link not found". Tell Genesis to keep the link, and then attach the sensor to it:

```python
self.robot = self.scene.add_entity(
    gs.morphs.URDF(
        file="urdf/go2/urdf/go2.urdf",
        links_to_keep=["imu"],  # <~ don't merge this link into the base
    )
)

self.imu = self.scene.add_sensor(
    gs.sensors.IMU(
        entity_idx=self.robot.idx,
        link_idx_local=self.robot.get_link("imu").idx_local,
    )
)
```

If your URDF doesn't have a link for the sensor, you can add one, with a fixed joint like the `imu_joint` above.

In an MJCF file, the same thing is a `<body>` with no joint, inside the body the sensor is mounted on. Genesis keeps these as their own links, so there's no `links_to_keep` setting to add:

```xml
<body name="base">
  <!-- ... -->
  <body name="imu" pos="-0.02557 0 0.04232" />
</body>
```

If your MJCF file marks the sensor with a `<site>`, Genesis won't load it. Add a body in the same place, with the same `pos`.

### If you don't want to change your model

You might not want to edit the model file, like when it comes from the robot's manufacturer or is exported from your CAD program. In that case, attach the sensor to the link it's mounted on and give it the position yourself:

```python
self.imu = self.scene.add_sensor(
    gs.sensors.IMU(
        entity_idx=self.robot.idx,
        link_idx_local=self.robot.get_link("base").idx_local,
        pos_offset=(-0.02557, 0.0, 0.04232),  # <~ from the link's origin to the sensor
    )
)
```

Measure the position in your CAD model, or on the robot, starting from the link's origin.

This only works when your IMU faces the same way as the link, with its x, y and z axes lined up with the link's axes. The axes of your real IMU are usually printed on the board, or drawn in its datasheet.

!!! warning "Don't use `euler_offset` to rotate an IMU"

    The IMU has a `euler_offset` setting for a sensor that's mounted at an angle, but as of Genesis 1.5.0 it has a bug. The readings are right until the robot turns or tilts, and wrong after that. If your IMU is mounted at an angle, add a link for it to your model instead, as shown above. The rotation of a link works correctly.

### Check your work

Set `draw_debug=True` to draw the sensor's readings as arrows in the viewer:

```python
gs.sensors.IMU(
    entity_idx=self.robot.idx,
    link_idx_local=self.robot.get_link("imu").idx_local,
    draw_debug=True,
    debug_acc_scale=0.03,  # <~ make the arrows longer
    debug_gyro_scale=0.3,
)
```

<video autoplay="" muted="" loop="" playsinline="" src="../media/sensors_imu_debug.webm" style="width: 100%;"></video>

The arrows start at the sensor, so you can see where it's mounted. The red arrow is the acceleration and the green arrow is the angular velocity. When the robot is still, the red arrow should point straight up. The arrows are only drawn for the first environment.

To see the arrows in a [recorded video](recording.md), set `debug=True` on your camera.

Then compare the numbers to your real robot. Do each of these with both, and the readings should match:

| Position                  | Acceleration reading                  |
| ------------------------- | ------------------------------------- |
| Sitting still and level   | About 9.8 on z, and near zero on x and y |
| Nose tipped down          | x goes negative                       |
| Rolled onto its left side | y goes negative                       |

These signs are for a sensor with x pointing forward, y pointing left and z pointing up. If your real IMU reports something different, your simulated one should too.

## Read it in your observations

`observations.read_imu` returns six values for each robot: the linear acceleration (x, y, z), and then the angular velocity (x, y, z):

```python
ObservationManager(
    self,
    cfg={
        "imu": {
            "fn": observations.read_imu(imu=self.imu),
        },
        # ...
    },
)
```

Here's a reading from a Go2 standing still:

```
linear acceleration:  0.62,  0.14,  9.67   (m/s²)
angular velocity:    -0.01, -0.32,  0.01   (rad/s)
```

Notice the 9.67 on the z axis. An accelerometer at rest doesn't read zero. It reads the force holding it up against gravity, about 9.8 m/s² pointing up. Your real IMU does the same thing.

You can also read the sensor yourself, in a reward or a custom function:

```python
reading = self.imu.read()
reading.lin_acc  # <~ shape (num_envs, 3)
reading.ang_vel  # <~ shape (num_envs, 3)
```

### Which way is down?

Most walking and balancing policies observe the direction of gravity, so they know which way the body is tilted. The examples use `get_projected_gravity()`, which is exact. A real robot has to estimate it from the IMU.

`observations.imu_projected_gravity` does this estimate in the simulator, from the accelerometer and gyroscope readings:

```python
"projected_gravity": {
    "fn": observations.imu_projected_gravity(imu_sensor=self.imu),
},
```

Since it's built from the IMU readings, any noise or delay you add to the sensor carries through to it. The [Puck example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_balance) uses both of these functions.

## Make it behave like the real one

A new sensor is still perfect. It reads the exact value, with no delay. Add the flaws of your real sensor with these settings:

```python
self.imu = self.scene.add_sensor(
    gs.sensors.IMU(
        entity_idx=self.robot.idx,
        acc_noise=(0.1, 0.1, 0.1),  # <~ random noise on each axis (m/s²)
        gyro_noise=(0.01, 0.01, 0.01),  # <~ random noise on each axis (rad/s)
        delay=self.dt,  # <~ readings arrive one step late
    )
)
```

| Setting                                | What it does                                                       |
| -------------------------------------- | ------------------------------------------------------------------ |
| `acc_noise`, `gyro_noise`              | Random noise added to every reading                                |
| `acc_bias`, `gyro_bias`                | A constant offset                                                  |
| `acc_random_walk`, `gyro_random_walk`  | An offset that slowly drifts over time                             |
| `acc_resolution`, `gyro_resolution`    | The smallest change the sensor can report                          |
| `delay`                                | How late the readings are, in seconds. Use a multiple of your `dt` |
| `jitter`                               | A random extra delay. It can't be larger than `delay`              |

Use the numbers from your sensor's datasheet when you have them. The values above are only an example.

The exact value is still there when you want it, like for a reward or the critic's observations:

```python
truth = self.imu.read_ground_truth()
```

## Distance sensors

A `Raycaster` measures the distance to whatever is in front of it. You can use it to simulate an ultrasonic range finder, a lidar, or a depth camera. This one is the ultrasonic sensor from the [wheeled robot navigation example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot_navigation):

```python
self.ultrasonic = self.scene.add_sensor(
    gs.sensors.Raycaster(
        pattern=gs.sensors.SphericalPattern(
            fov=(15.0, 15.0),  # <~ a 15 degree cone
            n_points=(5, 5),
        ),
        entity_idx=self.robot.idx,
        link_idx_local=self.robot.get_link("Ultrasonic_HC-SR04_PCB").idx_local,
        pos_offset=(0.0, 0.0, 0.03),  # <~ from the link's origin to the sensor
        euler_offset=(0.0, -90.0, 0.0),  # <~ turn the rays to point out the front of the board
        min_range=0.02,
        max_range=4.0,  # <~ meters
        return_points=False,
    )
)
```

The position and link work the same way as [the IMU's](#put-it-where-the-real-one-is). The rays point along the link's x axis, so use `euler_offset` (roll, pitch and yaw, in degrees) when your sensor faces a different way. Unlike the IMU, `euler_offset` works correctly here.

Read it with `observations.raycaster_distance`:

```python
"ultrasonic": {
    "fn": observations.raycaster_distance(
        sensor=self.ultrasonic,
        reduce="min",  # <~ only the nearest distance, like a real ultrasonic sensor
        normalize=True,  # <~ scale the distance to 0-1
    ),
},
```

Leave out `reduce` to get the distance from every ray, which is what you want for a lidar or a depth camera.

Set `draw_debug=True` on the sensor to draw a dot wherever a ray hits something:

<video autoplay="" muted="" loop="" playsinline="" src="../media/sensors_raycaster_debug.webm" style="width: 100%;"></video>

To measure the ground under and around your robot, see the [height scan](managers/terrain.md#height-scan) on the Terrain Manager page.

## Other sensors

Genesis has more sensors than the ones on this page, including contact, contact force, joint torque, and cameras. They're all added with `scene.add_sensor()` in the same way, and most of them can be drawn with `draw_debug=True`. For foot steps and collisions, the [Contact Manager](managers/contact.md) is usually easier, since it comes with reward and termination functions.

## Next steps

- Decide what your real robot can sense in [Sim to Real](sim_to_real.md)
- Scale, clip and add history to your readings with the [Observation Manager](managers/observation.md)
- Supply the same readings on your robot with the [deployment guide](deployment.md#where-each-observation-comes-from)
