"""
Train a spec, the way an example's ``train.py`` trains its environment.

    python -m genesis_forge_studio.train_spec spec.json --log_dir runs/go2/20260101-120000 -n 4096

The number of environments and iterations default to the spec's ``training`` settings. The spec
is copied into the log directory, so every run records exactly what it trained.

With ``--resume``, a run goes on from one of its checkpoints, up to the same number of iterations.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("spec", type=Path)
parser.add_argument("--log_dir", type=Path, required=True)
parser.add_argument("-n", "--num_envs", type=int, default=None)
parser.add_argument("-i", "--max_iterations", type=int, default=None)
parser.add_argument("-d", "--device", choices=["gpu", "cpu"], default="gpu")
parser.add_argument("--resume", type=Path, default=None, metavar="CHECKPOINT")


def main() -> None:
    args = parser.parse_args()

    # Genesis and torch are slow to import, so import them here to keep --help fast
    import genesis as gs
    import torch

    from genesis_forge.spec import Spec, SpecEnvironment
    from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

    from .resumable_runner import ResumableRunner
    from .wandb_logging import prepare_wandb

    spec = Spec.from_file(args.spec)
    training = spec.training
    num_envs = args.num_envs or training.num_envs
    max_iterations = args.max_iterations or training.max_iterations

    if training.logs_to_wandb:
        prepare_wandb(args.log_dir)

    backend = gs.gpu
    if args.device == "cpu":
        backend = gs.cpu
        torch.set_default_device("cpu")
    gs.init(logging_level="warning", backend=backend)

    log_dir: Path = args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "spec.json").write_text(spec.to_json(), encoding="utf-8")
    print(f"Logging to: {log_dir}")

    env = SpecEnvironment(spec, num_envs=num_envs, headless=True)
    if training.video is not None and env.camera is not None:
        video_interval = training.video.every_n_iterations
        env = VideoWrapper(
            env,
            video_length_sec=training.video.length_sec,
            out_dir=str(log_dir / "videos"),
            iteration_trigger=lambda iteration: iteration % video_interval == 0,
        )
    env = RslRlWrapper(env)
    env.build()
    env.reset()

    runner = ResumableRunner(
        env, copy.deepcopy(training.cfg), str(log_dir), device=gs.device
    )
    first_iteration = 0
    if args.resume is not None:
        first_iteration = runner.resume(args.resume)
    runner.learn(
        num_learning_iterations=max_iterations - first_iteration,
        init_at_random_ep_len=False,
    )
    env.close()


if __name__ == "__main__":
    main()
