"""
Export a trained run for a robot, as a deployment bundle or a robot starter kit.

    python -m genesis_forge_studio.export_run runs/go2/20260101-120000 --checkpoint model_100.pt --out go2.gfb

Run it in the experiment's folder, since the spec's files are relative to that. The last line it
prints is the result as JSON.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genesis_forge.spec import Spec

# How many of the innermost calls to show of an error's traceback
TRACEBACK_FRAMES = 6

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("log_dir", type=Path)
parser.add_argument("--checkpoint", required=True, help="a file in the run's folder")
parser.add_argument("--out", type=Path, required=True, help="the .gfb file to write")
parser.add_argument(
    "--kit", type=Path, help="also write a robot starter kit, to this .zip file"
)


def main() -> None:
    args = parser.parse_args()
    try:
        warnings = export(args.log_dir, args.checkpoint, args.out, args.kit)
        result = {"ok": True, "warnings": warnings}
    except (Exception, SystemExit) as error:
        result = {
            "ok": False,
            "error": str(error) or type(error).__name__,
            "output": traceback.format_exc(limit=-TRACEBACK_FRAMES),
        }
    print(json.dumps(result))


def export(log_dir: Path, checkpoint: str, out: Path, kit: Path | None) -> list[str]:
    """
    Write the bundle, and the starter kit if there's a path for one.

    Returns:
        A sentence for everything the policy observes that a robot may not be able to measure,
        and for every curriculum item whose changes the bundle may be missing.
    """
    # Imported here, so that main reports an error in importing them
    import genesis as gs
    import torch

    from genesis_forge.deployment import unmeasured_observations, write_starter_kit
    from genesis_forge.spec import Spec, SpecEnvironment
    from genesis_forge.training import Experiment, export_rsl_rl_bundle
    from genesis_forge.wrappers import RslRlWrapper

    require_safe_checkpoint(log_dir / checkpoint)
    torch.set_default_device("cpu")
    gs.init(backend=gs.cpu, logging_level="warning")

    # The run's own copy of the spec, since the experiment's may have been edited since
    spec = Spec.from_file(log_dir / "spec.json")
    env = RslRlWrapper(SpecEnvironment(spec, num_envs=1))
    # The bundle holds the observations' settings, and a curriculum can change those. This sets the
    # ones it schedules by iteration to what they were when the checkpoint was saved.
    env.iteration = checkpoint_iteration(checkpoint)
    env.build()
    env.reset()

    experiment = Experiment(
        name=spec.name,
        log_dir=log_dir,
        cfg=spec.training.cfg,
        checkpoint=log_dir / checkpoint,
    )
    bundle = export_rsl_rl_bundle(env, experiment, out, overwrite=True)
    if kit is not None:
        write_starter_kit(env.unwrapped, bundle, kit)
    unmeasured = unmeasured_observations(env.unwrapped)
    # The studio shows these as plain text, without Markdown's code marks
    warnings = [warning.replace("`", "") for warning in unmeasured.values()]
    return [*warnings, *unrestored_changes(spec)]


def unrestored_changes(spec: Spec) -> list[str]:
    """
    A sentence for each curriculum item that may have changed what the policy observes, in a way
    that the iteration alone doesn't say. That's one with an ``increment`` or a ``when``, or one
    that uses the person's own function.
    """
    observation_managers = {
        manager.id for manager in spec.managers if manager.cls == "ObservationManager"
    }
    warnings = []
    for manager in spec.managers:
        if manager.cls != "CurriculumManager":
            continue
        for name, item in manager.args.get("cfg", {}).items():
            function = item["fn"]["$fn"]
            args = item["fn"].get("args") or {}
            is_built_in = function.startswith("curriculum.")
            target = args.get("target", {}).get("$ref", "")
            changes_observation = target.partition(".")[0] in observation_managers
            is_scheduled = args.get("iterations") is not None and not item.get("when")
            if is_built_in and (is_scheduled or not changes_observation):
                continue
            changed = f"{args['param']} of {target}" if is_built_in else "something"
            warnings.append(
                f"The curriculum's {name} may have changed {changed} during training, and the "
                "export can't tell what it had reached at this checkpoint. If it changes what "
                "the policy observes, the export has the starting value. To fix that, put the "
                "value it reached in the spec.json in the run's folder, and export again."
            )
    return warnings


def checkpoint_iteration(checkpoint: str) -> int:
    """The training iteration a checkpoint is from, like 100 for ``model_100.pt``."""
    # Imported here, so that main reports an error in importing it
    from .runs import CHECKPOINT_FILE

    match = CHECKPOINT_FILE.fullmatch(checkpoint)
    return int(match[1]) if match else 0


def require_safe_checkpoint(path: Path) -> None:
    """
    Refuse a checkpoint that has more in it than numbers and settings.

    A checkpoint can hold code that runs when it's loaded, and rsl_rl loads it without checking.
    Someone could have sent this one along with their workspace.

    Raises:
        ValueError: It has something else in it, or it can't be read.
    """
    import torch

    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            f"{path.name} is damaged, or has something in it besides a trained policy, so the "
            "studio won't load it. A checkpoint like that could run code on your computer."
        ) from error


if __name__ == "__main__":
    main()
