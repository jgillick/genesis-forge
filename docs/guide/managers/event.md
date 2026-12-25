# Event Manager

The Event Manager runs everything that happens _to_ the entities in your environment, in
three modes:

| Mode          | When it runs                                              | What it's for                                                                |
| ------------- | --------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `on_startup`  | Once, when the environment is built                       | Domain randomization: give each environment its own slightly different robot |
| `on_reset`    | At the start of every episode                             | Spawning positions, reset poses, per-episode randomization                   |
| `on_interval` | On each environment's own random timer, during an episode | Pushes, disturbances, anything the policy has to recover from                |

The built-in functions come from three modules: [`mdp.reset`](../../api/mdp/reset.md)
places and poses an entity, [`mdp.randomize`](../../api/mdp/randomize.md) varies its
mass, center of mass and friction, and [`mdp.events`](../../api/mdp/events.md) pushes
it around mid-episode. An event that happens all at once runs in any mode. One that
lasts, like `push_force`, only runs in `on_interval`, where a timer gives it a start and
an end.

You can see a full example in [examples/domain_randomization](https://github.com/jgillick/genesis-forge/tree/main/examples/domain_randomization).

## Basic usage

```python
from genesis_forge import ManagedEnvironment
from genesis_forge.managers import EventManager
from genesis_forge.mdp import events, randomize, reset


class MyEnv(ManagedEnvironment):
    # ...

    def config(self):
        self.event_manager = EventManager(
            self,
            # Once, when the environment is built
            on_startup={
                # Each environment's feet have their own amount of grip
                "foot_friction": {
                    "fn": randomize.friction(
                        entity=self.robot,
                        link_names=".*_foot",
                        ratio_range=(0.7, 1.3),
                    ),
                },
            },
            # At the start of every episode
            on_reset={
                "position": {
                    "fn": reset.position(
                        entity=self.robot,
                        position=(0.0, 0.0, 0.4),  # X, Y, Z
                        quat=(1.0, 0.0, 0.0, 0.0),  # W, X, Y, Z quaternion
                        zero_velocity=True,
                    ),
                },
            },
            # On each environment's own timer, during an episode
            on_interval={
                # Instantly change the robot's velocity every 5-10 seconds
                "kick": {
                    "fn": events.push_velocity(
                        entity=self.robot,
                        linear={"x": (-0.5, 0.5), "y": (-0.5, 0.5)},  # m/s
                    ),
                    "interval_range_s": (5.0, 10.0),
                },
                # Push the robot with 10-40 newtons, for 0.1-0.3 seconds
                "shove": {
                    "fn": events.push_force(
                        entity=self.robot,
                        force=(10.0, 40.0),
                    ),
                    "interval_range_s": (4.0, 8.0),
                    "duration_range_s": (0.1, 0.3),
                },
            },
        )
```

## Event configuration

Each event takes these values:

| Value              | Where         | What it does                                                                                                      |
| ------------------ | ------------- | ----------------------------------------------------------------------------------------------------------------- |
| `fn`               | Any mode      | The event function, constructed with its params                                                                   |
| `interval_range_s` | `on_interval` | How long to wait before the event fires. Leave it out to only fire the event manually.                            |
| `duration_range_s` | `on_interval` | How long the event lasts. Required for an event that lasts, like `push_force`, and rejected for one that doesn't. |

Both ranges are in seconds, and take either a number or a `(min, max)` pair that every environment draws its own time from. The interval is counted from the end of the previous event, and starts over when the environment resets.

Entries in `on_reset` and `on_startup` run in the order you declare them, so an event can
build on what an earlier one wrote.

!!! warning "Caution"

    The event will never fire if the episode is shorter than the interval. Keep `interval_range_s` well below your episode length. With a 10 second episode, use something like `(2.0, 5.0)`.

## Resetting the entity/robot

The functions in [`genesis_forge.mdp.reset`](../../api/mdp/reset.md) set an entity's
starting state. They run in order, so a later entry sees what an earlier one did:

```python
on_reset = {
    # First, place the robot at the center of the rough subterrain
    "position": {
        "fn": reset.subterrain_center(
            entity=self.robot,
            terrain_manager=self.terrain_manager,
            subterrain="rough",
            height_offset=0.4,
        ),
    },
    # Then spin it to face a random direction
    "rotation": {
        "fn": reset.set_rotation(
            entity=self.robot,
            z=(0.0, 2 * math.pi),
        ),
    },
}
```

## Domain randomization

A policy trained on one exact robot model learns that robot, down to its exact masses and
friction. The randomizers in [`genesis_forge.mdp.randomize`](../../api/mdp/randomize.md)
give each of your parallel environments a slightly different robot, so the policy learns
to work across a range, which is what it meets on real hardware.

```python
on_startup = {
    # How much grip the feet have, as a ratio of the model's friction
    "foot_friction": {
        "fn": randomize.friction(
            entity=self.robot,
            link_names=".*_foot",
            ratio_range=(0.7, 1.3),
        ),
    },
    # Scale the mass of the body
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
}
```

In this example we put these in `on_startup` because writing mass or friction into the simulator is slow
enough to cost you training throughput, and a robot's mass distribution doesn't change
between episodes anyway. `friction` and `link_com` can go in `on_reset` too, at that cost.

!!! warning "Caution"

    Keep `link_mass` in `on_startup` if you also use `link_mass_shift`. On
    genesis-world >= 1.4 `link_mass_shift` has no native mass shift to call, so it
    writes the mass outright, and a scale that runs on every reset and a shift
    overwrite each other. For a mass that changes per episode, use `link_mass_shift`
    on its own.

`randomize.link_mass_shift` works well in `on_reset`. It adds mass instead of
scaling it, for a load your robot carries in one episode and not the next, and
`min_step_count_between_reset` keeps it from changing the mass on every single episode:

```python
on_reset = {
    # Up to 1kg of cargo on the robot's back, changed at most once every 100 steps
    "cargo": {
        "fn": randomize.link_mass_shift(
            entity=self.robot,
            link_names="base",
            mass_range=(0.0, 1.0),  # kg
            min_step_count_between_reset=100,
        ),
    },
}
```

!!! note "Scene options"

    `link_mass`, `link_mass_shift` and `link_com` write per-environment values, so your
    scene needs `batch_links_info=True`:

    ```python
    self.scene = gs.Scene(
        rigid_options=gs.options.RigidOptions(
            batch_links_info=True,
        ),
    )
    ```

`link_names` takes a name or a regex pattern, or a list of either, and defaults to every
link. `friction` gives all the matched links the same ratio by default, since a set of feet
on one floor usually wants one coefficient. Pass `per_link=True` for one each.

## Pushing the robot

The functions in [`genesis_forge.mdp.events`](../../api/mdp/events.md) knock the robot
around mid-episode, so the policy learns to recover:

| Function        | What it does                                                                       | Duration           |
| --------------- | ---------------------------------------------------------------------------------- | ------------------ |
| `push_velocity` | Instantly adds to the velocity of the robot's base                                 | None, it's instant |
| `push_force`    | Pushes one of the robot's links in a random horizontal direction, never up or down | Required           |

`push_velocity` is the easier one to tune, because it has the same effect on any robot, big or small. `push_force` is closer to a real push, but it depends on your robot's mass. You can estimate the change in velocity with:

```
change in velocity = force * duration / mass

30 N * 0.2 s / 15 kg = 0.4 m/s
```

## Changing events during training

It can help to start with small pushes, and make them stronger as your robot learns:

```python
self.event_manager["shove"].fn.force = (20.0, 60.0)

# Used the next time each environment starts waiting
self.event_manager.on_interval["shove"].interval_range_s = (2.0, 5.0)
```

Looking an event up by name searches all three modes, so every event needs its own
name. Reusing one across two modes is an error.

The axes of `push_velocity` are a dictionary, so set the whole thing instead of changing one of its values:

```python
self.event_manager["kick"].fn.linear = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
```

You can also turn a manager off, for example in your evaluation script, so the robot is
judged without random shoves:

```python
env.event_manager.enabled = False
```

That turns the whole manager off, so put the events you want to switch off in a
manager of their own.

## Debug visualization

See your events as they happen:

```python
EventManager(
    self,
    on_interval={...},
    debug_visualizer=True,
    debug_visualizer_cfg={
        "min_display_s": 0.5,  # Show every event for at least half a second
    },
)
```

Events are shown in the environments that your scene renders, which you set with `rendered_envs_idx`:

```python
self.scene = gs.Scene(
    vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
    # ...
)
```

Each event function decides what to draw. The built-in pushes show a red arrow in the direction of the push. A longer arrow is a stronger push. Torque and angular velocity are not shown.

You can change how an event looks on the function itself:

```python
events.push_force(
    entity=self.robot,
    force=(10.0, 40.0),
    debug_style={
        "color": (0.0, 0.0, 1.0, 1.0),
        "arrow_max_length": 1.0,
    },
)
```

!!! note "Recording with a camera"

    The debug visuals will always appear in the interactive viewer, but a camera will only render them if it was created with `debug=True`:

    ```python
    self.camera = self.scene.add_camera(
        pos=(-2.5, -1.5, 1.0),
        lookat=(0.0, 0.0, 0.3),
        debug=True,  # <~ show the debug visuals
    )
    ```

!!! tip "Many environments"

    To keep the viewer fast and uncluttered, render just a few environments with `rendered_envs_idx`.

## Triggering an event

Fire an event on the next step, without waiting for its timer:

```python
self.event_manager.trigger("shove")  # all environments
self.event_manager.trigger("shove", [0, 1])  # only some environments
```

Leave out `interval_range_s` for an event that only fires when you trigger it:

```python
on_interval = {
    "stop": {
        "fn": stop_moving(entity=self.robot),  # <~ a custom event (see below)
    },
}
```

An event that lasts still needs `duration_range_s`, so it knows when to end.

## Privileged observations

Your real robot can't sense how hard it's being pushed, but this can be a useful observation for the critic:

```python
ObservationManager(
    self,
    name="critic",
    cfg={
        # ...
        "push": {
            "fn": lambda env: self.event_manager["shove"].fn.current_force,
            "scale": 0.02,  # 50 N becomes 1.0
        },
    },
)
```

## Custom event functions

Let's create an event that suddenly stops the robot. `reset.zero_all_dofs_velocity` already does this, but it makes the shortest example. An event that happens all at once extends `EventMdpFn`, and its `__call__` method runs when the event fires:

```python
from dataclasses import dataclass

import torch
from genesis.engine.entities import RigidEntity

from genesis_forge import GenesisEnv
from genesis_forge.managers import EventMdpFn


@dataclass(kw_only=True, eq=False)
class stop_moving(EventMdpFn):
    """Suddenly stop the robot."""

    entity: RigidEntity | None = None

    def build(self):
        # Falls back to env.robot when entity is None
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        self._entity.zero_all_dofs_velocity(envs_idx)
```

Then add it to the event manager, like any other event:

```python
self.event_manager = EventManager(
    self,
    on_interval={
        "stop": {
            "fn": stop_moving(entity=self.robot),
            "interval_range_s": (5.0, 10.0),
        },
    },
)
```

An event that happens all at once, like this one, works in any of the three modes.
Only `on_interval` entries take `interval_range_s` and `duration_range_s`.

An event that lasts for a length of time extends `DurationEventMdpFn`, with one or more of these methods:

- `start(envs_idx)`: Called once, when the event fires
- `step(envs_idx)`: Called on every step that the event is active, including the first
- `end(envs_idx)`: Called once, when the event is over or the environment resets

For example, let's lift the robot with a constant force:

```python
import genesis as gs

from genesis_forge.managers import DurationEventMdpFn
from genesis_forge.utils import apply_external_wrench


@dataclass(kw_only=True, eq=False)
class lift(DurationEventMdpFn):
    """Lift the robot."""

    entity: RigidEntity | None = None
    force: float = 10.0

    def build(self):
        self._entity = self.resolve_entity(self.entity)
        self._force = torch.zeros((self.env.num_envs, 1, 3), device=gs.device)
        self._force[:, :, 2] = self.force

    def step(self, envs_idx: torch.Tensor):
        # Genesis clears external forces after every step
        apply_external_wrench(
            self._entity,
            links_idx_local=[0],  # base link
            envs_idx=envs_idx,
            force=self._force[envs_idx],
        )
```

An event that lasts also needs a duration:

```python
self.event_manager = EventManager(
    self,
    on_interval={
        "lift": {
            "fn": lift(entity=self.robot, force=20.0),
            "interval_range_s": (5.0, 10.0),
            "duration_range_s": (0.5, 1.0),
        },
    },
)
```

To show your event in the debug visualizer, create a [marker](../debug_visualizer.md) in `build`, and add a `debug_draw` method that shows it in the environments it's given. `envs_idx` can be empty, which hides it:

```python
from genesis_forge.debug import SphereMarker

@dataclass(kw_only=True, eq=False)
class lift(DurationEventMdpFn):
    """Lift the robot, with a ball on it while it's lifted."""

    entity: RigidEntity | None = None
    force: float = 10.0

    def build(self):
        # ...
        self._marker = SphereMarker(self.env, radius=0.05, color=(0.0, 1.0, 0.0, 0.5))

    def step(self, envs_idx: torch.Tensor):
        # ...

    def debug_draw(self, envs_idx: torch.Tensor):
        visible = torch.zeros(self.env.num_envs, dtype=torch.bool, device=gs.device)
        visible[envs_idx] = True
        self._marker.update(self._entity.get_pos(), visible=visible)
        return []
```

!!! warning "Draw with a marker, not `scene.draw_debug_*`"

    On Genesis 1.5 and later a raw draw call puts its object in every rendered
    environment, so your event looks like it is happening everywhere at once. A marker
    places one object per environment.

## Next steps

- [Actuator Manager](actuator.md) - Randomize joint gains, friction and encoder bias
- [Observation Manager](observation.md) - Add privileged observations for the critic
- [Built-in reset functions](../../api/mdp/reset.md)
- [Built-in randomizers](../../api/mdp/randomize.md)
- [Built-in push events](../../api/mdp/events.md)
