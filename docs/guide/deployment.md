# Deploy to Robot

Once your policy is trained, your robot needs to give it observations and use its actions exactly the way your environment did in training. That means recreating two things:

- **Observation assembly:** where each value sits in the observation, the clip and scale applied to it, and how many previous steps are stacked with the current one.
- **Action processing:** the scale, offset and clipping applied to the policy's output, and which joint each number belongs to.

Recreating these by hand is tedious and easy to get slightly wrong, and a small mistake shows up as a robot that misbehaves for no obvious reason. Genesis Forge does it for you. It exports both from your environment, and gives you a small runtime that applies them on your robot, between your sensors and your motors.

This page covers exporting a policy and running it on your robot. For how to train a policy that holds up on real hardware, see [Sim to Real](sim_to_real.md).

You can see a full example in [examples/wheeled_robot](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot), which goes from training to a real four-wheeled car.

## The two pieces

| Package                                                                                                        | Where it runs         | Depends on                               |
| -------------------------------------------------------------------------------------------------------------- | --------------------- | ---------------------------------------- |
| `genesis-forge`                                                                                                | Your training machine | Genesis, torch, the RL framework         |
| [`genesis-forge-runtime`](https://github.com/jgillick/genesis-forge/tree/main/packages/genesis-forge-runtime/) | The robot             | numpy (plus `onnxruntime` if you use it) |

Your robot never installs the simulator. The runtime is small enough for a Raspberry Pi.

## The whole flow

Once you have a trained policy, a short script exports your environment into a portable bundle:

```python
from genesis_forge.training import Experiment, export_rsl_rl_bundle
from genesis_forge.wrappers import RslRlWrapper

gs.init(logging_level="warning", backend=gs.gpu)  # <~ gs.cpu if you don't have a GPU

# Build your environment
env = MyEnv(num_envs=1)
env = RslRlWrapper(env)
env.build()

# Export the environment and the trained policy
exp = Experiment.load("go2_walk")  # <~ the training settings and last saved policy in ./logs/go2_walk
bundle = export_rsl_rl_bundle(env, exp, "./go2_walk.gfb")
print(bundle.describe())   # bundle summary
```

This writes a single file. Copy it to your robot.

`export_rsl_rl_bundle()` is for policies trained with RSL-RL. It turns the policy into an [ONNX](https://onnx.ai) file, which your robot can run without torch, and checks that it still gives the same actions as the trained one. If you trained with another library, export the policy with that library, and pass the file to [`export()`](#exporting).

If you trained in [Genesis Forge Studio](../studio/guide.md#deploy-to-a-robot), you don't need a script. Choose **Deploy** on the run's page.

Then, on the robot, another short script loads the bundle and turns your sensor readings into observations, and the policy's actions into motor targets:

```python
from genesis_forge_runtime import load_bundle

bundle = load_bundle("go2_walk.gfb")
observation_assembler = bundle.create_observation_assembler()
action_processor = bundle.create_action_processor()

while True:
    observation = observation_assembler.assemble({...})   # your sensor readings
    actions = policy(observation) # get actions from your policy
    targets = action_processor.process(actions)  # actions -> DOF targets
    send_to_motors(targets.by_joint)
```

The [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot) has this whole path working on a real car: `train.py`, then `deploy.py`, and finally `on_robot/run.py` on a Raspberry Pi. Read through it once before you write your own.

## The robot starter kit

Instead of writing the robot's program yourself, you can start from one that's made for your environment:

```python
from genesis_forge.deployment import write_starter_kit

write_starter_kit(env.unwrapped, bundle, "./go2_walk.zip")
```

The zip file has everything to copy to your robot:

| File | What it is |
| ---- | ---------- |
| `go2_walk.gfb` | The bundle |
| `run.py` | Runs the policy at the rate it was trained at, and stops the motors when you stop the program or it has an error |
| `README.md` | How to set it up, the motor gains it was trained with, and what to do on the first run |
| `requirements.txt` | The Python packages it needs |

There are three functions to fill in, because they depend on your hardware: `read_sensors`, `send_to_motors` and `stop_motors`. `read_sensors` lists each value the policy needs, with a comment that says what it is. For example:

```python
def read_sensors() -> dict:
    # TODO: Replace each ... with values from your robot
    return {
        # The command the policy is asked to follow, like a target velocity or pose,
        # from a command manager. In order: lin_vel_x, lin_vel_y, ang_vel_z.
        "velocity_cmd": ...,

        # The position of the entity's DOFs. One value for each joint, in the order of
        # JOINTS.
        "dof_position": ...,
    }
```

The comments come from the docstring of each observation function. For a better one, add a `description` and `units` to the observation in your environment.

Before you fill anything in, check that the install works on the robot. This doesn't use the sensors or motors:

```bash
python run.py --check
```

`stop_motors` is called when you press Ctrl-C, when there's an error, when the program is stopped with `kill`, and when your SSH session drops.

!!! warning "Set a command timeout on your motor controllers"

    Nothing can call `stop_motors` if the program freezes or is killed with `kill -9`, or if the computer crashes or loses power. The motors could then keep following the last target they got. Many motor controllers have a command timeout, which stops the motor when no new command arrives for a short time. If yours do, turn it on before the first run.

When you train the policy again, export a new starter kit if you changed the joints or the kind of action, like from positions to velocities. `run.py` won't start with a bundle that moves the joints differently.

The kit also works for recurrent policies (LSTM and GRU). They have a memory, which `run.py` carries from one step to the next.

## Exporting

By default, `export()` writes a `.gfb` file. This is the **bundle**, an archive that holds:

```
manifest.json         # the deployment contract, human readable
golden.npz            # recorded input/output pairs, for an on-robot smoke test
policy/               # your exported policy, if you passed one
  policy.onnx
  policy.onnx.data    # its weights, when the export put them in a separate file
```

A policy isn't always one file. ONNX can put its weights in a separate `.onnx.data` file, and the policy won't load without it. Give the export function every file:

```python
export(env, "./go2_walk",
  policy_path=[
    "./policy.onnx",
    "./policy.onnx.data",
  ]
)
```

On the robot, `bundle.policy_files` gives you the file names in the order you listed them, and `bundle.policy_dir` is the folder they're in, relative to the bundle's root.

To look at `manifest.json` while you're working, pass `archive=False` to get a plain directory instead of a single file:

```python
export(env, "./go2_walk", policy_path="policy.onnx", archive=False)
```

`load_bundle` reads either one, so nothing in your control loop changes. A `.gfb` is a zip file, so `unzip go2_walk.gfb` works too.

### The parity check

Before it writes anything, the export runs the robot-side code against your training environment, with the same inputs. If the two disagree, it stops with an error and doesn't write the bundle:

```
ParityError: Parity failed in action manager 'action_manager' (position). tick 2: the
deployment processor and the manager's process_actions produced different joint targets.
Largest difference 4.500e-01 at index 1: deployment produced 1.35, training produced
0.9 (tolerance rtol=1.3e-06, atol=1e-05). The bundle was not written.
```

So if you have a bundle, it passed the check. The check covers the two halves differently:

- **Action processing is checked completely.** The robot-side processor is compared to the manager's own `process_actions`, so the scale, offset, clipping and joint order all have to match.
- **Observation assembly is only checked for layout.** Both sides are given the same values, which proves that the order, scaling and history stacking agree. Your observation functions never run during the check, so it can't tell whether the `dof_pos` your robot reports uses the same units, sign and zero point as training did. See [Where each observation comes from](#where-each-observation-comes-from).

### Recording where the bundle came from

When your robot misbehaves, the first question is which export it's running. Every bundle records when it was exported, and the Genesis Forge and torch versions. `export_rsl_rl_bundle()` adds the checkpoint too. `export()` can't know which one you trained, so pass that in yourself:

```python
export(
    env,
    "./go2_walk",
    policy_path="policy.onnx",
    additional_provenance={
        "checkpoint": "logs/my_run/model_500.pt",
        "framework": "rsl_rl",
        "framework_version": "5.4.2",
    },
)
```

Those values are saved under `additional`:

```json
"provenance": {
  "exported_at": "2026-08-27T18:02:27+00:00",
  "genesis_forge_version": "1.0.0",
  "torch_version": "2.13.0",
  "additional": { "checkpoint": "logs/my_run/model_500.pt", ... }
}
```

Anything that can be saved as JSON works, like a git commit or your robot's serial number.

## Running on the robot

Install only the runtime:

```bash
uv add genesis-forge-runtime
# or: pip install genesis-forge-runtime
```

Copy the bundle over, and load it:

```python
from genesis_forge_runtime import load_bundle

bundle = load_bundle("./go2_walk.gfb")
print(bundle.describe())
```

```
Bundle: go2_walk
  control rate: 50.0 Hz (dt=0.02)
  observation vector: 45 values (15 per tick x 3 history)
  values you supply each tick:
    - robot_ang_vel (3 values), in rad/s -- Body-frame angular velocity
    - dof_pos (12 values), in rad -- Joint positions relative to the default pose
    - actions (12 values) -- Previous policy output
  joint targets produced (12):
    - [position] FL_hip, FL_thigh, FL_calf, ...
```

Then the control loop:

```python
import numpy as np
from genesis_forge_runtime import load_bundle

bundle = load_bundle("./go2_walk.gfb")
observation_assembler = bundle.create_observation_assembler()
action_processor = bundle.create_action_processor()
policy = ...  # see "Running the policy" below

while True:
    observation = observation_assembler.assemble({
        "robot_ang_vel": my_imu.read(),
        "dof_pos": my_actuators.positions(),
        "actions": action_processor.last_raw_actions,
    })

    actions = policy(observation)
    targets = action_processor.process(actions)
    for joint_name, target in targets.by_joint.items():
        my_actuators.set_position(joint_name, target)
```

Everything is passed by name, and nothing is filled in for you. An entry that's missing, the wrong size, or not recognized raises an error. So does a policy output with a `NaN` or infinity in it.

### Where each observation comes from

`bundle.describe()` lists what to supply on each step, but not where to get it. Every entry is one of three kinds, and the third is where deployments usually go wrong.

**1. Read straight from a sensor.** Joint positions and velocities from your encoders, or angular velocity from an IMU. Pass in the raw reading. The assembler applies the same scaling as training, so if you scale it yourself, it's scaled twice.

**2. Previous actions.** Many walking policies observe their own last output. You read this from the action processor, not from hardware. Which property to use depends on how you wrote the observation in training:

| In training                                        | On the robot                                             |
| -------------------------------------------------- | -------------------------------------------------------- |
| `observations.current_actions()`                   | `action_processor.last_raw_actions`                      |
| `observations.current_actions(action_manager=mgr)` | `action_processor.last_raw_actions_by_manager["<name>"]` |
| `action_manager.get_actions()`                     | `action_processor.last_target_actions`                   |

The first two are the raw policy output, and the third is the processed joint targets. Nothing warns you if you pick the wrong one. With one action manager, they're often the same size, so the assembler accepts either.

**3. Calculated, with no sensor behind it.** Values like `projected_gravity` and `base_lin_vel` come from simulator state that no sensor reports. On the robot, you calculate them from an IMU's orientation, a state estimator, or something similar. If your robot has no way to produce a value, give it to the critic only in training, so the policy doesn't need it. See [Sim to Real](sim_to_real.md#only-observe-what-you-can-sense) for how.

### Match the control rate and gains

The bundle records the rate the policy was trained at (`bundle.manifest.control_hz`)
and the actuator gains from training:

```python
for actuator in bundle.manifest.actuators:
    print(
      actuator.joint_names,
      actuator.values["kp"],
      actuator.values["kv"],
    )
```

The policy has no clock. It only turns observations into actions. The rate still matters, for two reasons:

- Each action is held until the next step, so a slower loop applies every command for longer.
- Observation history covers a span of time, so at a different rate the same history covers a longer or shorter span.

Balancing and walking policies are sensitive to both. A wheeled robot following velocity commands is much less so.

Match the gains for the same reason. The policy learned what a target does to a joint with those gains. Check both before you blame the policy.

### Reset when you restart control

Call `observation_assembler.reset()` and `action_processor.reset()` whenever you start or restart the loop. This fills the observation history with zeros, which is how every training episode began, so your robot starts from a state the policy knows.

### The first run

A policy that behaved well in the simulator can still do something violent on a real floor. Put your robot on a stand or in a harness, and keep a hand on the power. Leave the processor's `check_finite` on, so a `NaN` stops the loop before it reaches a motor.

#### Check the install first

Before you connect the motors, check that the runtime on your robot gives the same results it gave on your training machine. A different numpy version or a damaged copy of the bundle could change them.

The bundle comes with test data for this. During the export, the parity check sent a few random actions through the action processor, and saved both the actions and the joint targets that came out. Send the same actions through the processor on your robot, and you should get the same targets:

```python
import numpy as np
from genesis_forge_runtime import load_bundle

bundle = load_bundle("go2_walk.gfb")
action_processor = bundle.create_action_processor()
action_processor.reset()

saved_actions = bundle.golden["raw_actions"]
saved_targets = bundle.golden["joint_targets"]

for actions, expected in zip(saved_actions, saved_targets):
    targets = action_processor.process(actions).targets
    np.testing.assert_allclose(targets, expected, rtol=1e-4, atol=1e-5)  # <~ raises an error if they differ

print("The runtime matches training")
```

This doesn't run your policy, so it only tells you the runtime is working. To check the policy itself, see [Verifying the exported policy](#verifying-the-exported-policy).

### Troubleshooting

If your robot misbehaves, here's what to look for, starting with the most likely:

- **A wrong observation.** The units, frame or sign don't match training. This is by far the most common, and the export can't catch it. See [Where each observation comes from](#where-each-observation-comes-from).
- **The wrong previous actions.** `last_raw_actions` and `last_target_actions` are different values, and often the same size, so the wrong one is accepted without an error.
- **Control rate.** A loop that runs at 30 Hz, because inference and I/O time weren't counted, isn't the 50 Hz the policy trained at. Time your loop from `bundle.manifest.dt`. See [Match the control rate and gains](#match-the-control-rate-and-gains).
- **Actuator gains.** Match `bundle.manifest.actuators`.
- **No reset.** The history is left over from a previous run or a long pause.
- **The exported policy.** If the observation normalizer was left out of the ONNX file, every check above still passes. See [Verifying the exported policy](#verifying-the-exported-policy).

[Sim to Real](sim_to_real.md#when-it-doesnt-match-the-simulator) has more symptoms and what causes them.

## Running the policy

The runtime doesn't run your policy for you. In the examples above, `policy()` stands in for sending observations to your policy and getting actions back. You can run your exported policy with whatever you like. ONNX is the usual choice on a small computer, since `onnxruntime` installs without torch.

For example, with ONNX:

```bash
uv add genesis-forge-runtime onnxruntime
# or: pip install genesis-forge-runtime onnxruntime
```

```python
import onnxruntime

# Unpack the bundle to get at the policy file
with bundle.unpacked() as directory:
    policy_file = str(directory / bundle.policy_path)
    session = onnxruntime.InferenceSession(policy_file)

actions = session.run(
    None,
    {"obs": observation[None, :].astype("float32")}
)[0].ravel()
```

TorchScript works too:

```python
import torch

with bundle.unpacked() as directory:
    module = torch.jit.load(directory / bundle.policy_path).eval()

with torch.no_grad():
    actions = module(
        torch.from_numpy(observation)[None, :]
    ).numpy().ravel()
```

### Exporting the policy

**RSL-RL:** `export_rsl_rl_bundle()` does this for you, as shown in [the whole flow](#the-whole-flow). If you only want the policy file, RSL-RL comes with an ONNX exporter:

```python
runner = OnPolicyRunner(env, cfg)
runner.load(checkpoint)

runner.export_policy_to_onnx(
    path="./exported",
    filename="policy.onnx",
)
```

It includes the observation normalizer in the exported file, and names the input `obs` and the output `actions`.

**skrl** doesn't have an exporter. Wrap the deterministic policy together with its state preprocessor, and export that with `torch.onnx.export`. Two details matter:

- `RunningStandardScaler` keeps its statistics in float64, so cast them to float32 first.
- It clamps normalized observations to ±5.0. If you leave that out, the exported policy agrees with training on ordinary inputs, and differs on extreme ones.

For **TorchScript**, trace or script the same wrapped policy and save it with `torch.jit.save`. The normalizer has to be inside what you trace, the same as for ONNX.

### Verifying the exported policy

`export_rsl_rl_bundle()` checks that the exported policy gives the same actions as the trained one, and doesn't write the bundle if they're different. `export()` packages your policy files without opening them, so if you use it directly, that check is up to you. It's worth doing. A normalizer that didn't make it into the exported file is a common reason for a policy to fail on a real robot, and nothing else would catch it.

`bundle.golden["observations"]` holds the observations the parity check ran on, which are good inputs to compare with. For an example, see the `verify_onnx_policy` function in the wheeled robot's [deploy.py](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot/deploy.py).

## Built-in action managers

All four of the built-in action managers deploy with no extra work. The bundle records which one produced each target, as `deploy_type`:

| Manager                             | `deploy_type`            | Targets are                                      |
| ----------------------------------- | ------------------------ | ------------------------------------------------ |
| `PositionActionManager`             | `position`               | Joint positions                                  |
| `PositionWithinLimitsActionManager` | `position_within_limits` | Joint positions, mapped into each joint's limits |
| `VelocityActionManager`             | `velocity`               | Joint/wheel velocities                           |
| `TorqueActionManager`               | `torque`                 | Joint torques                                    |

## Custom action managers

First, check whether you need one. If your manager only scales, offsets and clips, subclass `AffineDofActionManager` and set `deploy_type`. The runtime's `AffineProcessor` already handles that, so you don't write any code for the robot.

For anything else, your manager describes its processing as plain data, and you write a processor for the robot that does the same thing. On the training side:

```python
from genesis_forge.managers.action.base import BaseActionManager, DeploymentActionConfig

class CartesianImpedanceActionManager(BaseActionManager):
    deploy_type = "cartesian_impedance"

    def get_deployment_config(self):
        return DeploymentActionConfig(
            deploy_type=self.deploy_type,
            config={
                # One float per joint. Raises if the environments disagree, so
                # a value randomized per environment never sneaks into the bundle.
                "stiffness": self.per_joint_deployment_values(self._stiffness, "stiffness"),
            },
            processor_import_path="my_robot.processors:CartesianImpedanceProcessor",
        )
```

And on the robot, in a module that uses numpy instead of pytorch:

```python
import numpy as np
from genesis_forge_runtime import ActionManagerProcessor

class CartesianImpedanceProcessor(ActionManagerProcessor):
    def reset(self):
        # Config arrives as plain JSON data, so convert once here rather than
        # on every tick. `reset` runs at construction and at episode start.
        self._stiffness = np.asarray(self.spec.config["stiffness"], dtype=np.float32)

    def process(self, actions):
        return np.asarray(actions, dtype=np.float32) * self._stiffness
```

The parity check compares your processor to your `process_actions`, the same way it does for the built-in ones.

## Only load your own bundles

!!! warning "Caution"

    A bundle with a custom processor records the processor's import path, and `create_action_processor()` imports that module, which runs its code. A bundle from someone else can name any module on your robot, so only load bundles you made yourself.

## Next steps

- Train a policy that holds up on hardware with [Sim to Real](sim_to_real.md)
- Supply the same sensor readings in training with [Sensors](sensors.md)
- Run the whole path on a real car with the [wheeled robot example](https://github.com/jgillick/genesis-forge/tree/main/examples/wheeled_robot)
