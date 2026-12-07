# Coming from Isaac Lab

If you've built a manager-based environment in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/), Genesis Forge will feel familiar. Its managers were inspired by Isaac Lab's, and most of what you know carries over: observations, rewards, terminations, commands, events, and training with RSL-RL.

This page shows where things have moved, and what to watch for when you bring an environment over.

## What's different

| | Isaac Lab | Genesis Forge |
| --- | --- | --- |
| **Simulator** | Isaac Sim, which needs an NVIDIA GPU | [Genesis](https://genesis-world.readthedocs.io/en/latest/), which runs on a Mac, an AMD or NVIDIA GPU, or a CPU |
| **Environment** | A tree of `@configclass` config classes | One Python class, with the managers created in `config()` |
| **Functions and their settings** | A function, plus a `params` dict | The function is constructed with its settings: `rewards.base_height(target_height=0.3)` |
| **Pointing at a robot or joints** | `SceneEntityCfg("robot", joint_names=[...])` | Pass in the manager: `entity_manager=self.robot_manager` |
| **Robot model** | USD | URDF, MJCF or USD |
| **Running a task** | Register it with `gym.register`, then run `train.py --task=...` | Your own `train.py` creates your environment class |
| **Curriculum** | `CurriculumManager` | A few lines of your own code. See [Curriculum](curriculum.md) |
| **Deploying to a robot** | Not included | [Export a bundle](deployment.md), and run it with a numpy-only runtime |

## Where things moved

| Isaac Lab | Genesis Forge |
| --- | --- |
| `ManagerBasedRLEnv` and `ManagerBasedRLEnvCfg` | [`ManagedEnvironment`](environment.md) |
| `DirectRLEnv` | [`GenesisEnv`](../api/environments/genesis.md) |
| `InteractiveSceneCfg` | A `gs.Scene`, built in your environment's `__init__` |
| `ArticulationCfg` actuators (`stiffness`, `damping`, `effort_limit`) | [Actuator Manager](managers/actuator.md) (`kp`, `kv`, `max_force`) |
| `ArticulationCfg.init_state` | [Entity Manager](managers/entity.md) reset functions, and the Actuator Manager's `default_pos` |
| `ActionsCfg` with `JointPositionActionCfg` | [`PositionActionManager`](managers/action.md) |
| `ObservationsCfg`, `ObsGroup` and `ObsTerm` | [Observation Manager](managers/observation.md), one for each group |
| `RewardsCfg` and `RewTerm` | [Reward Manager](managers/reward.md) |
| `TerminationsCfg` and `DoneTerm` | [Termination Manager](managers/termination.md) |
| `CommandsCfg` with `UniformVelocityCommandCfg` | [`VelocityCommandManager`](managers/command.md) |
| `EventTerm` with `mode="reset"` | [Entity Manager](managers/entity.md) `on_reset` |
| `EventTerm` with `mode="interval"` | [Event Manager](managers/event.md) |
| `ContactSensorCfg` | [Contact Manager](managers/contact.md) |
| `TerrainImporterCfg` and `TerrainGeneratorCfg` | [Terrain Manager](managers/terrain.md) and `TerrainLayout` |
| `RslRlVecEnvWrapper` | [`RslRlWrapper`](training.md) |
| The `--video` flag | [`VideoWrapper`](recording.md) |

## A reward config, side by side

Here are two rewards from an Isaac Lab velocity task:

```python
@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
```

Here's how you'd write them in Genesis Forge:

```python
class MyEnv(ManagedEnvironment):
    def config(self):
        # ...
        self.reward_manager = RewardManager(
            self,
            cfg={
                "track_lin_vel": {
                    "weight": 1.0,
                    "fn": rewards.command_tracking_lin_vel(
                        vel_cmd_manager=self.velocity_command,  # <~ the manager, not its name
                    ),
                },
                "action_rate": {
                    "weight": -0.01,
                    "fn": rewards.action_rate_l2(),
                },
            },
        )
```

The shape is the same: a name, a weight, and a function. The difference is that the function is created with its settings, so your editor can autocomplete them and catch a misspelled one.

Genesis Forge has its own set of built-in functions, and it isn't a copy of Isaac Lab's. Some share a name, like `action_rate_l2`, `lin_vel_z_l2` and `flat_orientation_l2`, but their settings and formulas aren't always identical. Others have a different name, and some have no match at all. Look each one up in the [API reference](../api/mdp/rewards.md) before you copy a weight over, and if there's no match, write your own.

## Writing your own function

In Isaac Lab, a reward with settings is a function that takes them as arguments, and they're filled in from the `params` dict:

```python
def base_height_l2(
    env, target_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_pos_w[:, 2] - target_height)
```

In Genesis Forge, it's a small class, and the settings are its fields:

```python
@dataclass(kw_only=True, eq=False)
class base_height_l2(MdpFn):
    target_height: float = 0.3
    entity_manager: EntityManager = None

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        pos = self.entity_manager.entity.get_pos()
        return torch.square(pos[:, 2] - self.target_height)
```

A function with no settings is still a plain function that takes `env`. See [custom reward functions](managers/reward.md#custom-reward-functions) for more, including functions that keep their own buffers.

## What carries over unchanged

- **Reward weights are scaled the same way.** Both multiply each reward by its weight and by the step's `dt`.
- **Action settings.** `scale` and `use_default_offset` mean the same thing in the `PositionActionManager`.
- **Timeouts.** A termination with `time_out=True` is treated as a timeout and not a failure.
- **Interval events.** The Event Manager uses the same `interval_range_s` setting.
- **Observation processing.** Noise is added first, then the value is clipped, then scaled.
- **RSL-RL.** It's the same library, with the same training settings, including `obs_groups`.

## What to watch for

!!! warning "Caution"

    **`dt` means something different.** In Isaac Lab, you set the simulator's `dt` and a `decimation`, and the policy acts every `dt x decimation` seconds. In Genesis Forge, the environment's `dt` is how often the policy acts, and the simulator's `substeps` divides it. An Isaac Lab task with `dt=0.005` and `decimation=4` becomes `dt=1 / 50` here.

A few other things work differently in Genesis Forge:

- **Genesis Forge has no startup events.** Isaac Lab can randomize a value once at startup, like mass or motor gains. In Genesis Forge, randomize it when an environment resets, with a [reset function](managers/entity.md) or the Actuator Manager's [`NoisyValue`](managers/actuator.md#domain-randomization).
- **Each observation group is its own manager.** Isaac Lab puts all of the groups in one `ObservationsCfg`. In Genesis Forge, you create one Observation Manager for the policy, and another with `name="critic"` for the critic. See [asymmetrical observations](managers/observation.md#asymmetrical-observations-policy-vs-critic).
- **Sensors are added in code.** Isaac Lab defines sensors in the scene config. In Genesis Forge, you add them to the scene in your environment's `__init__`, and they aren't loaded from your robot's model file. See [Sensors](sensors.md).
- **The physics are different.** Isaac Lab uses PhysX and Genesis Forge uses Genesis. They don't model contacts or motors the same way, so a policy trained in one won't behave the same in the other. Expect to retune your reward weights a little, and train again.

## Bringing your robot over

Genesis loads URDF, MJCF and USD files, so you have two ways to bring your robot over:

- **Use the URDF or MJCF file**, if your USD file was converted from one. This is what all of the Genesis Forge examples do.
- **Load the USD file** with `gs.morphs.USD` and `scene.add_stage()`. This needs the USD extra for Genesis (`pip install "genesis-world[usd]"`). `add_stage()` returns a list with every entity in the file, so pick your robot out of it. See the [Genesis docs](https://genesis-world.readthedocs.io/en/latest/) for the details.

Either way, copy the actuator settings from your `ArticulationCfg` into the [Actuator Manager](managers/actuator.md):

| Isaac Lab | Actuator Manager |
| --- | --- |
| `stiffness` | `kp` |
| `damping` | `kv` |
| `effort_limit` | `max_force` |
| `armature` | `armature` |
| `init_state.joint_pos` | `default_pos` |

Joint names can be matched with regular expressions in both, so patterns like `".*_hip_joint"` can be copied as they are.

## Should you switch?

If you have a large project in Isaac Lab that's working, or you depend on Isaac Sim's rendering, assets, or ready-made tasks, stay there. It's a great framework, and the ideas are the same in both.

Genesis Forge is a good fit if you want to:

- Train on the computer you already have, without an NVIDIA GPU
- Read your whole environment in one Python file
- Get from a trained policy to a real robot quickly, with the [deployment bundle](deployment.md)

## Next steps

- Run the [Quick Start](quick_start.md) to train your first policy in a few minutes
- See how an environment is put together in [Building an Environment](environment.md)
- Look up each manager's settings in [Managers](managers/index.md)
