from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.wrappers.wrapper import Wrapper


def train_parser(
    exp_name: str,
    max_iterations: int,
    num_envs: int = 4096,
) -> argparse.ArgumentParser:
    """
    A command line parser with the options a training script takes.

    | Option                   | Default                |
    | ------------------------ | ---------------------- |
    | `-n`, `--num_envs`       | `num_envs`             |
    | `-i`, `--max_iterations` | `max_iterations`       |
    | `-d`, `--device`         | `gpu` (or `cpu`)       |
    | `-e`, `--exp_name`       | `exp_name`             |

    Add your own options to the parser before you parse the arguments:

    ```python
    parser = train_parser(exp_name="go2-basic", max_iterations=155)
    parser.add_argument("--terrain", type=str, default="rough")
    args = parser.parse_args()
    ```

    Args:
        exp_name: The default experiment name.
        max_iterations: The default number of training iterations.
        num_envs: The default number of parallel environments.
    """
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "-n",
        "--num_envs",
        type=int,
        default=num_envs,
        help="The number of parallel environments",
    )
    parser.add_argument(
        "-i",
        "--max_iterations",
        type=int,
        default=max_iterations,
        help="The number of training iterations",
    )
    _shared_args(parser, exp_name)
    return parser


def play_parser(exp_name: str) -> argparse.ArgumentParser:
    """
    A command line parser with the options a script that runs a trained policy takes.

    | Option               | Default                |
    | -------------------- | ---------------------- |
    | `-d`, `--device`     | `gpu` (or `cpu`)       |
    | `-e`, `--exp_name`   | `exp_name`             |
    | `-c`, `--checkpoint` | `None` (latest)        |

    Args:
        exp_name: The default experiment name.
    """
    parser = argparse.ArgumentParser(add_help=True)
    _shared_args(parser, exp_name)
    parser.add_argument(
        "-c",
        "--checkpoint",
        type=str,
        default=None,
        help="The checkpoint to load: a file in the log folder, such as model_100.pt, or a path to one",
    )
    return parser


def _shared_args(parser: argparse.ArgumentParser, exp_name: str) -> None:
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="gpu",
        choices=("gpu", "cpu"),
        help="Run on the GPU or the CPU",
    )
    parser.add_argument(
        "-e",
        "--exp_name",
        type=str,
        default=exp_name,
        help="The experiment name, which is also its log folder name",
    )


def run_policy(
    env: GenesisEnv | Wrapper,
    policy: Callable[[Any], torch.Tensor],
) -> None:
    """
    Reset the environment and run the policy in it, until you close the viewer or press Ctrl+C.
    The environment is closed when it's done.

    Args:
        env: A built environment.
        policy: Returns the actions for the observations it's given.
    """
    obs, _ = env.reset()
    try:
        with torch.no_grad():
            while True:
                actions = policy(obs)
                obs, *_ = env.step(actions)
    except KeyboardInterrupt:
        pass
    except gs.GenesisException as e:
        if str(e) != "Viewer closed.":
            raise
    finally:
        env.close()
