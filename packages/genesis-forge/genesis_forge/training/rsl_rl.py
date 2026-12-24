from __future__ import annotations

import copy
import inspect
import tempfile
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import genesis as gs
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from genesis_forge.deployment import ExportError, capture_environment, export
from genesis_forge.training.experiment import Experiment
from genesis_forge.wrappers.rsl_rl import RslRlWrapper
from genesis_forge_runtime import Bundle

POLICY_FILENAME = "policy.onnx"

# How many steps the exported policy is compared with the trained one for. A recurrent policy
# carries its memory from one step to the next, so one step wouldn't show that it does.
CHECK_STEPS = 6
CHECK_SEED = 0
# How far apart their actions can be. ONNX adds numbers up in another order, so its float32
# results are never exactly the same, and larger actions differ by more.
CHECK_RTOL = 1e-3
CHECK_ATOL = 1e-4


def load_rsl_rl_policy(
    env: RslRlWrapper, exp: Experiment
) -> Callable[..., torch.Tensor]:
    """
    Load an experiment's policy, trained with RSL-RL's ``OnPolicyRunner``.

    ```python
    exp = Experiment.load("go2-basic")
    env = RslRlWrapper(Go2BasicEnv(num_envs=1, headless=False))
    env.build()

    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)
    ```

    Args:
        env: The environment, built and wrapped with the `RslRlWrapper`.
        exp: The experiment, from `Experiment.load()`.

    Returns:
        The inference policy, which returns the actions for the observations it's given.
    """
    return _load_runner(env, exp).get_inference_policy(device=gs.device)


def export_rsl_rl_bundle(
    env: RslRlWrapper, exp: Experiment, path: str | Path, **export_options: Any
) -> Bundle:
    """
    Export an experiment's environment and its RSL-RL policy to a deployment bundle.

    The policy is exported to ONNX, and has to give the same actions as the trained policy before
    the bundle is written.

    ```python
    exp = Experiment.load("go2-basic")
    env = RslRlWrapper(Go2BasicEnv(num_envs=1))
    env.build()

    bundle = export_rsl_rl_bundle(env, exp, "./go2_walk.gfb")
    print(bundle.describe())
    ```

    Args:
        env: The environment, built and wrapped with the `RslRlWrapper`.
        exp: The experiment, from `Experiment.load()`.
        path: Where to write the bundle.
        export_options: More arguments for `genesis_forge.deployment.export`.

    Returns:
        The bundle written.

    Raises:
        ExportError: The environment can't be exported, or the exported policy's actions are
            different from the trained policy's.
        ParityError: The robot's code disagreed with the environment. See
            `genesis_forge.deployment.export`.
    """
    policy = _load_runner(env, exp).get_inference_policy(device=gs.device)
    group = _observation_group(env, policy)
    provenance = {
        "checkpoint": str(exp.checkpoint),
        "framework": "rsl_rl",
        "framework_version": metadata.version("rsl-rl-lib"),
        **export_options.pop("additional_provenance", {}),
    }
    with tempfile.TemporaryDirectory(prefix="genesis-forge-policy-") as folder:
        policy_file = _export_onnx(policy, Path(folder))
        _check_onnx(policy, group, policy_file)
        # ONNX can write the weights to a second file, which the policy doesn't load without
        weights = sorted(Path(folder).glob(f"{POLICY_FILENAME}.*"))
        return export(
            env.unwrapped,
            path,
            policy_path=[policy_file, *weights],
            additional_provenance=provenance,
            **export_options,
        )


def _load_runner(env: RslRlWrapper, exp: Experiment) -> OnPolicyRunner:
    """RSL-RL's runner, with the experiment's checkpoint loaded."""
    runner = OnPolicyRunner(
        env, copy.deepcopy(exp.cfg), str(exp.log_dir), device=gs.device
    )
    # A checkpoint trained on a GPU can be loaded on a computer without one
    runner.load(str(exp.checkpoint), map_location=str(gs.device))
    return runner


def _observation_group(env: RslRlWrapper, policy: Any) -> str:
    """
    The name RSL-RL gives the policy's observations.

    Raises:
        ExportError: If the policy observes anything besides the one observation manager that a
            bundle describes. The robot couldn't give it the rest.
    """
    bundled = capture_environment(env.unwrapped).observation_manager.name
    groups = list(policy.obs_groups)
    if groups != [bundled]:
        raise ExportError(
            f"The policy was trained on these observation managers: {', '.join(groups)}. A "
            f"bundle can only describe one, which is '{bundled}' here. Train the policy on "
            f"'{bundled}' alone to deploy it."
        )
    return bundled


def _export_onnx(policy: Any, folder: Path) -> Path:
    """Write the policy to an ONNX file in the folder, as RSL-RL's own exporter does."""
    path = folder / POLICY_FILENAME
    # RSL-RL 5.5.1 and earlier require a verbose argument, and later versions don't accept it
    takes_verbose = "verbose" in inspect.signature(policy.as_onnx).parameters
    options = {"verbose": False} if takes_verbose else {}
    model = policy.as_onnx(**options).to("cpu").eval()
    torch.onnx.export(
        model,
        model.get_dummy_inputs(),
        str(path),
        export_params=True,
        opset_version=18,
        input_names=model.input_names,
        output_names=model.output_names,
    )
    return path


def _check_onnx(policy: Any, group: str, policy_file: Path) -> None:
    """
    Run the exported policy and the trained one on the same observations.

    Raises:
        ExportError: If their actions are different.
    """
    # Importing it takes a while, and only an export needs it
    from onnx.reference import ReferenceEvaluator

    exported = ReferenceEvaluator(str(policy_file))
    observation_name, *memory_names = exported.input_names
    memory = _empty_memory(exported)
    policy.reset()
    rng = np.random.default_rng(CHECK_SEED)
    for step in range(CHECK_STEPS):
        observations = rng.normal(size=(1, policy.obs_dim)).astype(np.float32)
        actions, *new_memory = exported.run(
            None, {observation_name: observations, **memory}
        )
        memory = dict(zip(memory_names, new_memory, strict=True))

        tensor = torch.from_numpy(observations).to(gs.device)
        # Not in torch.no_grad(), because PyTorch 2.16 can't run an LSTM that way on a Mac's CPU
        trained = policy(TensorDict({group: tensor}, batch_size=[1]))
        expected = trained.detach().cpu().numpy()
        matches = np.allclose(actions, expected, rtol=CHECK_RTOL, atol=CHECK_ATOL)
        if not matches:
            difference = float(np.abs(actions - expected).max())
            raise ExportError(
                f"The exported policy doesn't match the trained one. Given the same "
                f"observations, their actions differ by up to {difference:.3g} at step {step}. "
                f"The bundle was not written."
            )
    policy.reset()


def _empty_memory(exported: Any) -> dict[str, np.ndarray]:
    """
    What a recurrent policy remembers at the start of an episode, by input name. It's zeros. A
    policy without memory only has the observations as input, so this is empty.
    """
    _, *memory_inputs = exported.proto_.graph.input
    memory = {}
    for value in memory_inputs:
        shape = [size.dim_value for size in value.type.tensor_type.shape.dim]
        memory[value.name] = np.zeros(shape, dtype=np.float32)
    return memory
