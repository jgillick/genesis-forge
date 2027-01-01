# Genesis Forge — Developer Guide for AI Tools

A modular robotics RL training framework built on the Genesis physics simulator.
Provides a manager-based architecture for building Gymnasium-compatible parallel environments.

A uv workspace publishing two packages, released together by default, plus the
studio, which is released on its own:

| Path | Package | Runs on |
|------|---------|---------|
| `packages/genesis-forge/` | `genesis-forge` | the training machine; needs Genesis and torch |
| `packages/genesis-forge-runtime/` | `genesis-forge-runtime` | the robot; numpy only, never imports torch or Genesis |
| `packages/genesis-forge-studio/` | `genesis-forge-studio` | the training machine; a local web app (FastAPI + React) for running and watching experiments |

The studio's frontend lives in `packages/genesis-forge-studio/frontend/` and is
built into the package (gitignored) before `gf-studio` can serve it:

```bash
just studio-build            # build the frontend
uv run gf-studio -w .        # serve it for this folder, plus the repo's examples
just studio-dev              # or develop it: Vite on :5173, the API on :8765
just studio-check            # its frontend's types, lint, formatting and tests, as CI runs them
```

## Setup

```bash
uv sync
```

Tasks are run with [just](https://just.systems), which `uv sync` installs into
the venv as a dev dependency. Run them as `uv run just <task>`, or plain
`just <task>` with the venv active; `just` alone lists them.

Run the tests, which cover the pure-Python framework (config item dispatch, MDP
function lifecycle) against a fake environment — no Genesis scene, no GPU:

```bash
uv run pytest
```

Anything touching the simulator is verified by running an example briefly:

```bash
uv run --directory examples/stand_up python train.py -n 16 --max_iterations 1
```

To run every example this way (one iteration, 16 envs, CPU) against the repo's code:

```bash
just smoke                 # all of them
just smoke basic contacts  # only these
```

`template/` is a [copier](https://copier.readthedocs.io) template for new
projects (`copier.yml` at the repo root), copied from `examples/basic`. When the
basic example changes, update the template to match and check it:

```bash
just smoke-template   # create a project from the template and train it once
```

Each example has its own venv holding a **non-editable** copy of genesis-forge,
so repo changes are not picked up by default. Either shadow it:

```bash
PYTHONPATH=$PWD/packages/genesis-forge uv run --directory examples/stand_up python train.py -n 16 --max_iterations 1
```

or refresh the copy with `uv sync --directory examples/stand_up --reinstall-package genesis-forge`.

Rebuild docs and regenerate `llms.txt` / `llms-full.txt`:

```bash
just docs        # builds docs + copies llms files to repo root
just docs-serve  # live-reloading docs preview
```

When a subterrain type is added or its defaults change, re-render the terrain
guide's pictures (needs Genesis; `--cpu` without a GPU):

```bash
uv run python packages/genesis-forge/scripts/render_terrains.py
```

Likewise, when a debug marker is added or its look changes, re-render the debug
visualizer guide's pictures:

```bash
uv run python packages/genesis-forge/scripts/render_debug_markers.py
```

Cut a release. By default both packages ship together at the same version:
`just version` rewrites both pyprojects, the runtime pin, and `uv.lock`, then
commits and tags `vX.Y.Z`. `just build` refuses if those disagree, and
`just deploy` refuses unless HEAD carries the matching tag.

```bash
just version 1.1.0   # bump both, commit, tag v1.1.0
just build           # lint + test + uv build into dist/
just deploy          # uploads both to PyPI via twine
```

The packages always share a major.minor version, and genesis-forge pins the
runtime to that minor (`>=X.Y.Z,<X.(Y+1)`), so a patch to one package can ship
on its own. Each of `version`, `build`, and `deploy` has `-forge` and `-runtime`
variants; the tag is then `genesis-forge-vX.Y.Z` or `genesis-forge-runtime-vX.Y.Z`.
A new major or minor always goes through `just version`. The rules live in
`scripts/versions.py`.

```bash
just version-runtime 1.1.1   # runtime patch alone, tag genesis-forge-runtime-v1.1.1
just deploy-runtime          # uploads only genesis-forge-runtime
```

The studio has versions of its own, tagged `genesis-forge-studio-vX.Y.Z`. Its
`genesis-forge` requirement has to accept the workspace's version, so release
genesis-forge first when the studio needs a newer one:

```bash
just version-studio 0.1.0    # set its version, commit, tag genesis-forge-studio-v0.1.0
just build-studio            # lint + test + build it with its frontend
just deploy-studio           # uploads only genesis-forge-studio
```

## Architecture

### Manager pattern

`ManagedEnvironment` is the primary base class. Users subclass it and override
`config()` to register managers. The environment calls `config()` → `build()` →
loop of `step()` / `reset(envs_idx)`.

```python
class MyEnv(ManagedEnvironment):
    def config(self):
        self.actuator_mgr = ActuatorManager(self, ...)
        self.reward_mgr = RewardManager(self, cfg={...})
```

### Manager registration

Every manager calls `super().__init__(env, type="<type>")` — this triggers
`env.add_manager(type, self)` automatically. **Never call `env.add_manager()`
directly.** The `type` string must match one of the `ManagerType` literals in
`packages/genesis-forge/genesis_forge/managers/base.py`:

```
"action" | "actuator" | "reward" | "termination" |
"contact" | "terrain" | "entity" | "command" | "observation" |
"monitor" | "event" | "curriculum"
```

Constraints:
- Only **one** `RewardManager` and one `TerminationManager` per env
- Multiple managers of all other types are allowed

### MDP functions

An MDP function that takes **no params** is a plain function:

```python
def my_fn(env: GenesisEnv) -> torch.Tensor: ...
```

An MDP function **with params** subclasses `MdpFn` and declares them as
keyword-only dataclass fields. That single declaration is the constructor
signature, the attributes read in `__call__`, and the surface a curriculum
mutates — so params are type-checked and autocompleted at every one of them:

```python
@dataclass(kw_only=True, eq=False)
class my_reward(MdpFn):
    entity: RigidEntity | None = None
    target_height: float = 0.3

    def build(self):
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        pos = self._entity.get_pos()
        return torch.square(pos[:, 2] - self.target_height)
```

In a manager config the function is **constructed**, not referenced, and there
is no `params` dict:

```python
"height": {"weight": -50.0, "fn": my_reward(target_height=0.35)},
```

`eq=False` is part of the convention: MDP functions carry per-env buffers, so
two instances with equal params are not interchangeable, and the generated
`__eq__` would also make them unhashable.

Always write `@dataclass(kw_only=True, eq=False)` yourself — `MdpFn` also
applies it automatically via `__init_subclass__` as a backstop for a forgotten
decorator, but that backstop is invisible to griffe (which builds the
published API reference from source): an undecorated class still works
correctly, but its rendered constructor signature comes out empty.

End each MDP function's docstring with a `Tags:` line, after a blank line, so the
studio can group and find functions by it:

```python
    """
    Penalize joint poses far away from the default pose.

    Args:
        actuator_manager: ...

    Tags: posture, joints
    """
```

Use the tags already in use where one fits: survival, posture, motion, smoothness,
joints, energy, limits, commands, navigation, contact, gait, sensors, terrain,
randomization. The line must come last: `genesis_forge.spec.docstrings` reads it only
there, and `scripts/griffe_tags.py` drops it from the API reference.

Return shape conventions:
- Rewards and terminations: `(num_envs,)` — one scalar per parallel env
- Observations: `(num_envs, N)` — one vector per parallel env

Always use `gs.device` (not `"cuda"` or `"cpu"`) for tensor device placement.

### Stateful MDP functions

Allocate buffers in `build()`, never in `__init__` — `self.env` does not exist
until the manager binds the function during the environment build phase:

```python
@dataclass(kw_only=True, eq=False)
class my_reward(MdpFn):
    my_param: float = 1.0

    def build(self):
        self.buf = torch.zeros(self.env.num_envs, device=gs.device)

    def reset(self, envs_idx):
        self.buf[envs_idx] = 0.0

    def __call__(self, env: GenesisEnv) -> torch.Tensor: ...
```

`build()` is called once by the manager, and again whenever a declared param is
assigned. It must be **idempotent** and re-derive everything from the current
field values. Never call it yourself.

A buffer `build()` does not reallocate survives a param change — that is how a
function keeps per-env history across a curriculum step. Reallocating is
equally valid when the change invalidates that history; the choice belongs to
the function.

Only declared params trigger a rebuild. Anything else assigned on `self`
(per-step scratch state, buffers created in `build()`) does not.

A function that acts on an entity declares `entity` as a param, so there is one
contract for every event function. It resolves the entity in `build()`, which falls
back to `env.robot` when a config names none:

```python
@dataclass(kw_only=True, eq=False)
class my_reset(EventMdpFn):
    entity: RigidEntity | None = None
    my_param: float = 1.0

    def build(self):
        self._entity = self.resolve_entity(self.entity)

    def __call__(self, env, envs_idx): ...
```

A function that also takes the deprecated `entity_manager` passes both,
`resolve_entity(self.entity, self.entity_manager)`; `entity` wins when it was given.

`ResetMdpFn` and its 3-arg `__call__(env, entity, envs_idx)` are deprecated.

### Event functions

`EventManager` owns everything that happens *to* an entity, in three modes: `on_startup`
(once, at build), `on_reset` (per episode, at the point in the reset where entity state is
written), and `on_interval` (per-env random timer, right before `scene.step()`). The mode
is which dict the entry goes in, not something the function declares, so an `EventMdpFn`
works in any of them. A `DurationEventMdpFn` needs a timer to start and end it, so it runs
only in `on_interval`, which is also the only mode that takes `interval_range_s` /
`duration_range_s`.

The `build()`, `reset()` and param rules above apply to event functions too. Use
`EventMdpFn` for an event that happens all at once:

```python
@dataclass(kw_only=True, eq=False)
class my_event(EventMdpFn):
    entity: RigidEntity | None = None

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None: ...
```

Use `DurationEventMdpFn` for one that lasts. Implement at least one of these methods:

```python
@dataclass(kw_only=True, eq=False)
class my_lasting_event(DurationEventMdpFn):
    def start(self, envs_idx: torch.Tensor) -> None: ...  # once, when it fires
    def step(
        self, envs_idx: torch.Tensor
    ) -> None: ...  # every active step, including the first
    def end(
        self, envs_idx: torch.Tensor
    ) -> None: ...  # once, when it's over or the env resets
```

Leave out `interval_range_s` for an event that is only fired by `trigger()`.
`duration_range_s` is required for a `DurationEventMdpFn`, and an error otherwise:

```python
"shove": {
    "fn": events.push_force(entity=self.robot, force=(10.0, 40.0)),
    "interval_range_s": (4.0, 8.0),
    "duration_range_s": (0.1, 0.3),
},
```

Either kind can implement `debug_draw(envs_idx)`, which returns the debug objects it drew.
Apply forces with `utils.apply_external_wrench`, since Genesis 1.3 and 1.4 have different
APIs, and reapply them every step, since Genesis clears them after each `scene.step()`.

`MdpFnClass` and `ResetMdpFnClass` were the previous way to declare a stateful MDP
function (params via a config `params` dict, constructed by the manager, received
again at `__call__`). They have been removed: convert them to `MdpFn` subclasses
with keyword-only dataclass fields.

### Curriculum

A `CurriculumManager` item is a function (`fn`), an optional `when` condition and, for an
`(env)` function with a `when`, `cooldown_iterations`. `when` is always a function of
`(env)` that returns one bool, checked each time `fn` is about to run. `fn` is a
`CurriculumMdpFn` or a plain function, and its arguments decide when it runs. One of
`(env)` runs once per training iteration. One of `(env, envs_idx)` runs in
`CurriculumManager.reset()` for the envs whose episodes just ended. That's the first
manager to reset, so the episode's data hasn't been cleared yet. A curriculum changes an
MDP function by assigning its declared params, which rebuilds it, so it needs no
mechanism of its own. `curriculum.fn_param` only targets MDP functions; a custom manager
changes its own state in a method of `(env)`, passed as the item's `fn`. `reward_weight`,
`fn_param` and `command_range` each take either `iterations` (the values to set,
keyed on the training iteration to set each one at) or `increment` with an optional `limit`.

`curriculum.terrain_level` reads each subterrain's `level` from the `TerrainLayout`
(`TerrainManager.subterrain_levels`), sorted, so the terrain must come from one.

`env.iteration` is counted from the step count and `env.steps_per_iteration`, which the
training script passes from its RL config (`num_steps_per_env` for RSL-RL, `rollouts`
for skrl) when it creates the env, since neither library tells the env the iteration. An
example env that uses the clock takes `steps_per_iteration` in its own `__init__` and
passes it to `super().__init__()`. When resuming, the script
sets `env.iteration` to the checkpoint's iteration. Wrappers forward both properties to
the unwrapped env.

## What to avoid

- **Non-tensor per-env state** — always pre-allocate `torch.Tensor` buffers of
  shape `(num_envs, ...)`. Python scalars or lists break multi-env parallelism.
- **Calling `env.add_manager()` manually** — managers self-register in `__init__`.
- **Hardcoding device** — use `gs.device`, not `"cuda"` or `torch.device("cuda")`.
- **`transform_by_quat(vec, inv_quat(quat))`** — use `utils.to_base_frame(vec, quat)`,
  the same rotation in 7 tensor operations rather than 61. This math is launch bound at
  every batch size, so prefer one large operation to several small ones: measure before
  hand-expanding anything.
- **Allocating a constant tensor per call** — `torch.tensor([...], device=gs.device)`
  copies from the host every time, which can cost more than the math around it.
- **Writing entity state from a reward, termination, observation or monitor function** —
  those run after the step, so a write there reaches the observations the policy acts on
  next without ever being simulated. Writes belong in an `EventManager` event.

## Code style

In the studio's TypeScript, lines are up to 120 characters. A doc comment that needs more than
one line has `/**` and `*/` on lines of their own:

```ts
/**
 * Tells the server every few seconds that this page is open, and when it closes. The server quits a while after the
 * last page has closed.
 */
```

## Naming and file conventions

Paths in this section and the next are relative to
`packages/genesis-forge/genesis_forge/`, except the two marked from the repo root.

| What | Where |
|------|-------|
| Manager classes | `managers/` (flat layout) |
| Event manager, its config and debug visualizer | `managers/event/` |
| Curriculum manager and its config | `managers/curriculum/` |
| Debug markers (`DebugVisualizer`, `ArrowMarker`, ...) | `debug/` — the Genesis < 1.5 fallback is in `debug/legacy.py` |
| Monitors (`Monitor`, `DofMonitor`, `PowerMonitor`, `ActuatorMonitor`) | `managers/monitor/` |
| MDP functions | `mdp/rewards.py`, `terminations.py`, `observations.py`, `reset.py`, `randomize.py`, `mdp/curriculum/`, and `mdp/events/` |
| Config TypedDicts | Subclass `ConfigItemDict` from `managers/config/` |
| Terrain layouts and subterrain types | `terrain/` |
| Wrappers | `wrappers/` |
| Helpers for example train/eval/play scripts (`Experiment`, `run_policy`, ...) | `training/` — RSL-RL-specific code only in `training/rsl_rl.py` |
| Deployment export | `deployment/` — reads the contract off managers, gates it on parity. The robot starter kit's files are in `deployment/templates/` |
| Robot-side runtime | `packages/genesis-forge-runtime/genesis_forge_runtime/` (from the repo root) |
| JSON environment specs | `spec/` — the format, a registry read off the managers and MDP functions, `SpecEnvironment`, and `project.py`, which writes a spec out as a plain-Python project (`codegen.py` writes its `environment.py`) |
| The studio web app | `packages/genesis-forge-studio/genesis_forge_studio/` (from the repo root); its tools for AI assistants are in `mcp_tools/`, and `mcp_server.py` serves them at `/mcp` |
| Examples | `examples/<name>/environment.py` (from the repo root) |

## Key classes at a glance

| Class | File | Purpose |
|-------|------|---------|
| `GenesisEnv` | `genesis_env.py` | Base env, subclass for full manual control |
| `ManagedEnvironment` | `managed_env.py` | Config-driven env, override `config()` |
| `BaseManager` | `managers/base.py` | Abstract base; all managers inherit from this |
| `MdpFn` | `managers/config/mdp_fn.py` | Base for reward/termination/obs functions with params |
| `ResetMdpFn` | `managers/config/mdp_fn.py` | Deprecated: subclass `EventMdpFn` and declare `entity` as a param |
| `EventMdpFn` | `managers/config/mdp_fn.py` | Base for instant event functions (`__call__`), in any `EventManager` mode |
| `DurationEventMdpFn` | `managers/config/mdp_fn.py` | Base for event functions that last (`start`/`step`/`end`) |
| `EventManager` | `managers/event/event_manager.py` | Startup, reset and interval events: randomization, reset poses, pushes |
| `CurriculumMdpFn` | `managers/config/mdp_fn.py` | Base for curriculum functions: `(env)` runs once per training iteration, `(env, envs_idx)` as episodes end |
| `CurriculumManager` | `managers/curriculum/curriculum_manager.py` | Changes weights, params, command ranges and terrain levels as training progresses |
| `EntityManager` | `managers/entity_manager.py` | Deprecated: pass `entity` to an MDP function instead |
