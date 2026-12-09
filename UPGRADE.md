# Upgrade Guide

This document collects the breaking changes in each Genesis Forge release, and how to update your code.

## Upgrading to version 1.3

### Small items

- `ActionDelayBuffer` is now `DelayBuffer`, imported from `genesis_forge.managers`, since observations use it too. The old name still works, but is deprecated.
- The `EventManager`'s `cfg` argument is now `on_interval`. The old name still works, but is deprecated.
- The `EventManager`'s arguments are all keyword-only now, so a positional `EventManager(env, {...})` raises `TypeError`. Pass the dict as `on_interval={...}`.
- `EventManager.get_active(name)` is now `get_active_interval(name)`. There is no alias: only interval events have an active state.
- The `EntityManager` is deprecated. Pass `entity` to your MDP functions instead of `entity_manager`, and move an `on_reset` config to the `EventManager`. Both still work, but are deprecated.
- `ResetMdpFn` is deprecated: subclass `EventMdpFn` and declare the entity as a param. Subclassing it still works, including the old three-argument `__call__`.
- `reset.randomize_link_mass_shift` moved next to the other randomizers as `randomize.link_mass_shift`, and its `link_name` param is now `link_names` to match them. The old name still works, but is deprecated.
- `genesis_forge.utils` no longer re-exports `transform_by_quat` and `inv_quat`. Import them from `genesis.utils.geom`, or use `utils.to_base_frame`.
- With `delay_step`, an action manager (and `ActionDelayBuffer`) now repeats the first action after a reset until there's enough history for the delay. It used to send zero actions, which could pull the joints toward position 0 or the middle of their limits.

### Events: one manager for startup, reset and interval

The `EventManager` now owns everything that happens _to_ an entity, in all three modes:
once at startup, at the start of each episode, and on a timer during an episode. Entity
reset functions move out of the `EntityManager`, which is deprecated outright.

The old `cfg` argument is now `on_interval`. `cfg` still works, but is deprecated.

**Before:**

```python
self.robot_manager = EntityManager(
    self,
    entity=self.robot,
    on_reset={
        "position": {
            "fn": reset.position(position=(0.0, 0.0, 0.4)),
        },
    },
)
self.event_manager = EventManager(
    self,
    cfg={
        "push": {
            "fn": events.push_velocity(entity_manager=self.robot_manager, ...),
            "interval_range_s": (4.0, 8.0),
        },
    },
)
```

**After:**

```python
self.event_manager = EventManager(
    self,
    on_reset={
        "position": {
            "fn": reset.position(entity=self.robot, position=(0.0, 0.0, 0.4)),
        },
    },
    on_interval={
        "push": {
            "fn": events.push_velocity(entity=self.robot, ...),
            "interval_range_s": (4.0, 8.0),
        },
    },
)
```

`EntityManager`'s `on_reset` still works and still runs at the same point in the reset,
but it is deprecated and will be removed. `interval_range_s` and `duration_range_s`
belong to `on_interval` only; passing either in `on_startup` or `on_reset` is an error.

Event names have to be unique across the three modes, since looking one up searches all
of them. If an `EntityManager` reset item and an interval event happened to share a
name, rename one as you move it.

Entries in `on_reset` run in the order you declare them, at the point in the reset where
entity state is written. A reset event sees the same state `EntityManager.on_reset`
used to see, and a later entry sees what an earlier one wrote.

### Reset and event functions take the entity as a param

Every event function now has the same signature, whatever mode it runs in, and names the
entity it acts on as an ordinary param. This is what lets one function touch two
entities (placing a ball relative to a robot, say), and what lets the same function run
at startup, on reset, or on a timer.

**Before:**

```python
"position": {"fn": reset.position(position=(0.0, 0.0, 0.4))},
```

**After:**

```python
"position": {"fn": reset.position(entity=self.robot, position=(0.0, 0.0, 0.4))},
```

`entity` defaults to `env.robot` when you leave it out, so an environment that names its
robot `self.robot` can keep the shorter form.

The push events take `entity` too. `entity_manager` is still accepted, but deprecated:

**Before:**

```python
events.push_velocity(entity_manager=self.robot_manager, linear={"x": (-1.0, 1.0)})
```

**After:**

```python
events.push_velocity(entity=self.robot, linear={"x": (-1.0, 1.0)})
```

A function given both uses `entity`, so adding it is all it takes to migrate.

### Custom ResetMdpFn subclasses

`ResetMdpFn` is deprecated: subclass `EventMdpFn`, declare `entity` as a param, and drop
`entity` from `__call__`. Resolve the entity in `build()`, where `resolve_entity` falls
back to `env.robot` when the param is `None`.

Subclassing `ResetMdpFn` still works in the meantime: it declares `entity` for you,
resolves it before `build()`, and adapts a three-argument `__call__` to the new one. It
warns, so run your tests with `-W error::DeprecationWarning` to find what's left.

**Before:**

```python
@dataclass(kw_only=True, eq=False)
class my_reset(ResetMdpFn):
    height: float = 0.4

    def __call__(self, env: GenesisEnv, entity: RigidEntity, envs_idx: torch.Tensor):
        pos = entity.get_pos(envs_idx=envs_idx)
        pos[:, 2] = self.height
        entity.set_pos(pos, envs_idx=envs_idx)
```

**After:**

```python
@dataclass(kw_only=True, eq=False)
class my_reset(EventMdpFn):
    height: float = 0.4
    entity: RigidEntity | None = None

    def build(self):
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        pos = self._entity.get_pos(envs_idx=envs_idx)
        pos[:, 2] = self.height
        self._entity.set_pos(pos, envs_idx=envs_idx)
```

### The EntityManager is deprecated

The manager existed to cache an entity's base-frame state for the MDP functions that
read it in a step. Writing those rotations in their cross-product form made them about
four times faster, which left the cache saving less than the bookkeeping cost, so the
functions now read the entity directly and the manager has nothing left to do.

Pass `entity` wherever you passed `entity_manager`, and delete the manager. `entity`
defaults to `env.robot`, so you can leave it out entirely for a single-robot
environment.

**Before:**

```python
self.robot_manager = EntityManager(self, entity=self.robot)
RewardManager(
    self,
    cfg={
        "flat": {
            "weight": -1.0,
            "fn": rewards.flat_orientation_l2(entity_manager=self.robot_manager),
        },
    },
)
```

**After:**

```python
RewardManager(
    self,
    cfg={
        "flat": {"weight": -1.0, "fn": rewards.flat_orientation_l2(entity=self.robot)},
    },
)
```

If you read the manager's accessors yourself, the same values come from
`genesis_forge.utils`, or from the observation functions in an `ObservationManager`:

| Was | Now |
| --- | --- |
| `mgr.base_pos` | `entity.get_pos()` |
| `mgr.base_quat` | `entity.get_quat()` |
| `mgr.get_projected_gravity()` | `utils.entity_projected_gravity(entity)`, or `observations.entity_projected_gravity(entity=...)` |
| `mgr.inv_base_quat` | `inv_quat(entity.get_quat())`, from `genesis.utils.geom` |
| `mgr.get_linear_velocity(frame)` | `utils.entity_lin_vel(entity, frame)` |
| `mgr.get_angular_velocity(frame)` | `utils.entity_ang_vel(entity, frame)` |

The `utils` functions take the same `frame` argument the manager did. The matching
observation functions (`observations.entity_linear_velocity`,
`entity_angular_velocity`, `entity_projected_gravity`) read the base frame only, so
reach for `utils` when you want `frame="heading"`.

Three behavior changes come with this.

An MDP function resolves its entity in `build()` rather than on each call. A function
that names no entity in an environment with no `robot` now raises when the manager
builds instead of on the first step, and the fallback to `env.robot` is captured once
at build time, so reassigning `env.robot` afterwards no longer redirects it. Assigning
the function's own `entity` param does, since that triggers a rebuild.

The manager's accessors read the entity live, so each one returns a new tensor. They
used to write into a buffer allocated once and refreshed each step, which meant a
reference you held on to updated itself. Read the value where you use it rather than
keeping it.

`rewards.keep_clear` raised `ValueError` when it had no entity to measure from. It now
raises the `RuntimeError` every other function raises, from the shared resolution.

### Custom event debug drawing

An event's `debug_draw` can now be called with an empty `envs_idx`, so an event that draws with a marker can hide it. If your `debug_draw` assumes there's at least one environment, handle the empty case. See [Event Manager](docs/guide/managers/event.md).

## Upgrading to version 1.0

### Small items

- Deprecated parameters from previous versions have now been removed
- The action manager's deprecated `actuators` property has been removed. Use `actuator_manager`.
- `*_attr` params now take the object itself (e.g. `entity_attr="robot"` → `entity=self.robot`).
  See [below](#_attr-params-replaced-with-direct-object-references).
- `PositionActionManager` and `PositionWithinLimitsActionManager` no longer accept the `quiet_action_errors` argument.
- `BaseManager.__init__` no longer accepts the `enabled` argument, which it already ignored.
- `genesis-world>=1.3.0` is now required (previously `>=1.0.0`).
- Observation noise is now applied before `scale`

### Built-in MDP function params

Every built-in MDP function (rewards, terminations, observations, etc) are now _constructed_ with params,
instead of referenced with a separate `"params"` dict.

**Before:**

```python
"foo": {
    "fn": rewards.base_height,
    "params": {"target_height": 0.3},
}
```

**After:**

```python
"foo": {
    "fn": rewards.base_height(target_height=0.3),
}
```

This includes built-in functions that take no params. Functions like
`rewards.is_alive`, `rewards.terminated`, `rewards.action_rate_l2`,
`terminations.timeout`, and `reset.zero_all_dofs_velocity` are now classes too, so they
must be called with `()`.

**Before:**

```python
"timeout": {"fn": terminations.timeout, "time_out": True},
```

**After:**

```python
"timeout": {"fn": terminations.timeout(), "time_out": True},
```

### How to change mdp params during training

Params are now attributes on the function instance, not separate dict entries.

**Before:**

```python
self.reward_manager.cfg["base_height"].params["target_height"] = 0.3
```

**After:**

```python
self.reward_manager.cfg["base_height"].fn.target_height = 0.3
```

Changing several params at once should go through `update(...)` so the function rebuilds
internal state once instead of once per assignment:

```python
self.reward_manager.cfg["has_contact"].fn.update(
    min_contacts=2,
    threshold=1.0,
)
```

`increment_param()` and `increment_weight()` still work the same.

---

### Custom MdpFnClass / ResetMdpFnClass subclasses

If you wrote your own reward, termination, observation, or reset functions as
a `MdpFnClass` or `ResetMdpFnClass` subclass, convert them to use `MdpFn` / `ResetMdpFn` data classes:

> On 1.3 and later, `ResetMdpFn` is itself deprecated. Convert a `ResetMdpFnClass` with the
> recipe below and then follow [Custom ResetMdpFn subclasses](#custom-resetmdpfn-subclasses)
> to land on `EventMdpFn`, or go straight there. The two conversions are independent.

**Before:**

```python
class random_values(MdpFnClass):
    def __init__(self, env: GenesisEnv, size: int = 1, scale: float = 1.0):
        self.env = env
        self.size = size
        self.scale = scale
        self.build()

    def build(self):
        self._buffer = torch.zeros((self.env.num_envs, self.size), device=gs.device)

    def __call__(self, env, size, scale):
        return self._buffer.uniform_(-scale, scale)

...

"noise": {
    "fn": random_values,
    "params": {"size": 3, "scale": 0.5},
}
```

**After:**

```python
@dataclass(kw_only=True, eq=False)
class random_values(MdpFn):
    size: int = 1
    scale: float = 1.0

    def build(self):
        self._buffer = torch.zeros((self.env.num_envs, self.size), device=gs.device)

    def __call__(self, env):
        return self._buffer.uniform_(-self.scale, self.scale)

...

"noise": {
    "fn": random_values(size=3, scale=0.5),
}
```

Because `build()` runs again on every param change, setting
`fn.size = 5` mid-training reallocates the buffer at the new size automatically.

1. **Base class.** `MdpFnClass` → `MdpFn`. `ResetMdpFnClass` → `ResetMdpFn`.
2. **Add the decorator.** `@dataclass(kw_only=True, eq=False)` directly above the class.
3. **Delete `__init__`.** Its params become class-level field annotations with the
   same defaults.
4. **Simplify `__call__`.** Drop the repeated params from its signature — read them as
   `self.<param_name>` instead. It only ever takes `env` (plus `entity` and `envs_idx`
   for `ResetMdpFn`).
5. **Move setup into `build()`.** Anything your `__init__` computed from `env` /
   `entity` (buffers, derived values) belongs here instead — those aren't available
   until `build()`. It runs once at environment build, and again on every param
   change, so re-derive everything from the current field values each time.
6. **Drop any manual `self.build()` call.** The framework calls it for you now.

### Custom plain MDP functions

Any mdp function you defined as a plain function (not class-based function),
should still work the same as before (though, note, the params dict will likely be deprecated in the future):

```python
def my_custom_reward(env: GenesisEnv, target: float) -> torch.Tensor:
    # ... do reward calculations here ...

...

RewardManager(
    self,
    cfg={
        "my_reward": {
            "weight": 1.0,
            "fn": my_custom_reward,
            "params": {"target": 1.2},
        },
    },
)
```

### Legacy actuator kwargs on action managers.

`PositionActionManager` (and other
`BaseActionManager` subclasses) no longer accept actuator settings directly
(`joint_names`, `default_pos`, `pd_kp`, `pd_kv`, `max_force`, `damping`, `stiffness`,
`frictionloss`, `noise_scale`). Define these on an `ActuatorManager` instead:

**Before:**

```python
self.action_manager = PositionActionManager(
    self,
    joint_names=".*",
    default_pos={".*": 0.0},
    pd_kp=50,
    pd_kv=0.5,
)
```

**After:**

```python
self.actuator_manager = ActuatorManager(
    self,
    joint_names=".*",
    default_pos={".*": 0.0},
    kp=50,
    kv=0.5,
)
self.action_manager = PositionActionManager(
    self,
    actuator_manager=self.actuator_manager,
)
```

### Custom action managers

If you subclass `BaseActionManager`, the methods you override have changed:

- **`send_actions_to_simulation(self, actions)`** now receives the processed actions
  returned by `step()`, shape `(num_envs, num_dofs)`. Add the `actions` parameter to
  your override, or it fails with `TypeError: takes 1 positional argument but 2 were given`.
- **`process_actions(self, actions)`** no longer has a default. The base implementation
  used to return the actions unchanged, and now raises `NotImplementedError`. If you
  relied on that, override it with `return actions`.
- **`reset(envs_idx)`** now clears the raw, current, and last actions of the reset
  environments, along with the delay buffer. Call `super().reset(envs_idx)` if you
  override it.

For a scale/offset/clip action manager, consider subclassing the new
`AffineDofActionManager` instead, which implements `process_actions` for you.

**Before:**

```python
class MyActionManager(BaseActionManager):
    def send_actions_to_simulation(self):
        self.actuator_manager.control_dofs_position(self.get_actions(), self.dofs_idx)
```

**After:**

```python
class MyActionManager(BaseActionManager):
    def process_actions(self, actions):
        return actions

    def send_actions_to_simulation(self, actions):
        self.actuator_manager.control_dofs_position(actions, self.dofs_idx)
```

### Action manager param removed from some MDP functions

`rewards.dof_similar_to_default`, `observations.entity_dofs_position`,
`observations.entity_dofs_velocity`, and `observations.entity_dofs_force` no
longer accept `action_manager`. Pass
`actuator_manager` instead:

**Before:**

```python
"fn": rewards.dof_similar_to_default(action_manager=self.action_manager),
```

**After:**

```python
"fn": rewards.dof_similar_to_default(actuator_manager=self.actuator_manager),
```

### `*_attr` params replaced with direct object references

Parameters that referenced an environment object used to take the _name_ of the
attribute (`entity_attr="robot"`). Now they take the object itself (`entity=self.robot`).

This applies to everything except wrappers, like`VideoWrapper`'s `camera_attr`, since they're configured outside the environment and wont have a direct reference to the object.

**Before:**

```python
self.robot_manager = EntityManager(self, entity_attr="robot")
self.terrain_manager = TerrainManager(self, terrain_attr="terrain")
self.contact_manager = ContactManager(
    self,
    entity_attr="robot",
    with_entity_attr="terrain",
    ...
)
"fn": rewards.base_height(target_height=0.3, entity_attr="robot"),
```

**After:**

```python
self.robot_manager = EntityManager(self, entity=self.robot)
self.terrain_manager = TerrainManager(self, terrain=self.terrain)
self.contact_manager = ContactManager(
    self,
    entity=self.robot,
    with_entity=self.terrain,
    ...
)
"fn": rewards.base_height(target_height=0.3, entity=self.robot),
```

### `default_noise_scale` removed from `ActuatorManager`.

Use `NoisyValue` on individual values instead of a single global noise scale:

**Before:**

```python
self.actuator_manager = ActuatorManager(self, kp=50, default_noise_scale=0.02)
```

**After:**

```python
self.actuator_manager = ActuatorManager(self, kp=NoisyValue(50, 0.02))
```
