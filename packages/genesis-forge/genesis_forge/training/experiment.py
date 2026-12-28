from __future__ import annotations

import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Experiment:
    """
    A training run's log folder, and what's saved in it.

    Create one at the start of a training script, and load it in the scripts that use the
    trained policy:

    ```python
    # train.py
    exp = Experiment.create("go2-basic", cfg)
    runner = OnPolicyRunner(env, exp.cfg, str(exp.log_dir), device=gs.device)

    # eval.py
    exp = Experiment.load("go2-basic")
    policy = load_rsl_rl_policy(env, exp)
    ```

    Attributes:
        name: The experiment name, which is also the name of its log folder.
        log_dir: The log folder, which the training library writes its checkpoints and charts to.
        cfg: The training configuration.
        checkpoint: The policy checkpoint to load. Set by `load()`, and `None` for a new experiment.
    """

    name: str
    log_dir: Path
    cfg: Any = None
    checkpoint: Path | None = None

    CONFIG_FILENAME = "cfgs.pkl"
    """The file in the log folder that holds the training configuration."""

    @classmethod
    def create(
        cls, name: str, cfg: Any = None, root: str | Path = "./logs"
    ) -> Experiment:
        """
        Start a new experiment, with an empty log folder at ``<root>/<name>``.

        !!! warning
            An earlier run with the same name is deleted.

        Args:
            name: The experiment name.
            cfg: The training configuration, saved to the log folder so the policy can be loaded later.
                 If it isn't ready yet, pass it to `save_cfg()` when it is.
            root: The folder that holds the log folders of all experiments. A relative path starts from
                  the folder you run the script from.

        Raises:
            ValueError: The name doesn't point to a folder inside ``root``, such as ``""`` or ``".."``.
        """
        log_dir = Path(root) / name
        # The folder is deleted below, so a name like ".." must not reach outside the root
        if Path(root).resolve() not in log_dir.resolve().parents:
            raise ValueError(
                f"The experiment name '{name}' must name a folder inside '{root}'."
            )
        if log_dir.exists():
            shutil.rmtree(log_dir)
        log_dir.mkdir(parents=True)

        exp = cls(name=name, log_dir=log_dir)
        if cfg is not None:
            exp.save_cfg(cfg)
        return exp

    @classmethod
    def load(
        cls,
        name: str,
        checkpoint: str | Path | None = None,
        root: str | Path = "./logs",
        checkpoint_pattern: str = "model_*.pt",
    ) -> Experiment:
        """
        Load an experiment that has been trained.

        ```python
        exp = Experiment.load("go2-basic")  # <~ the latest RSL-RL checkpoint
        exp = Experiment.load("go2-multi-agent", checkpoint_pattern="checkpoints/agent_*.pt")  # <~ the latest skrl checkpoint
        ```

        Args:
            name: The experiment name.
            checkpoint: The policy checkpoint to load: a file in the log folder, such as ``model_100.pt``,
                        or a path to one. Defaults to the latest checkpoint that matches ``checkpoint_pattern``.
            root: The folder that holds the log folders of all experiments. A relative path starts from
                  the folder you run the script from.
            checkpoint_pattern: How your training library names its checkpoints, used to find the latest one.
                                See `latest_checkpoint()`.

        Raises:
            FileNotFoundError: The experiment, or the checkpoint, doesn't exist.
        """
        log_dir = Path(root) / name
        cfg_path = log_dir / cls.CONFIG_FILENAME
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"No experiment named '{name}' was found: '{cfg_path.resolve()}' doesn't exist. "
                "Run from the folder you trained in, or set `root` to your logs folder."
            )
        with open(cfg_path, "rb") as f:
            [cfg] = pickle.load(f)

        if checkpoint is None:
            checkpoint_path = cls.latest_checkpoint(log_dir, checkpoint_pattern)
        else:
            checkpoint_path = log_dir / checkpoint
            if not checkpoint_path.is_file():
                checkpoint_path = Path(checkpoint)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Couldn't find the checkpoint '{checkpoint}' in '{log_dir}', "
                    "or as a path from the current folder."
                )

        return cls(name=name, log_dir=log_dir, cfg=cfg, checkpoint=checkpoint_path)

    @staticmethod
    def latest_checkpoint(log_dir: str | Path, pattern: str = "model_*.pt") -> Path:
        """
        The checkpoint in the log folder with the highest number.

        The ``*`` in ``pattern`` marks where the number is, so files whose ``*`` part isn't a number,
        such as skrl's ``best_agent.pt``, are skipped.

        | Library           | Pattern                     |
        | ----------------- | --------------------------- |
        | RSL-RL            | ``model_*.pt``              |
        | skrl              | ``checkpoints/agent_*.pt``  |
        | Stable-Baselines3 | ``rl_model_*_steps.zip``    |

        Args:
            log_dir: The experiment's log folder.
            pattern: The checkpoint file names, relative to the log folder, with one ``*`` for the number.

        Raises:
            ValueError: The pattern doesn't have exactly one ``*``, or has another wildcard (``?`` or ``[``).
            FileNotFoundError: No checkpoints match the pattern.
        """
        # The text around the * is matched literally below, so it can't hold other wildcards
        if pattern.count("*") != 1 or "?" in pattern or "[" in pattern:
            raise ValueError(
                f"The checkpoint pattern '{pattern}' needs exactly one '*', where the number goes, "
                "and no other wildcards."
            )
        pattern = pattern.removeprefix("./")
        log_dir = Path(log_dir)
        prefix, suffix = pattern.split("*")

        numbered = {}
        for path in log_dir.glob(pattern):
            # The part of the file name that the * matched
            name = path.relative_to(log_dir).as_posix()
            number = name.removeprefix(prefix).removesuffix(suffix)
            if number.isdigit():
                numbered[int(number)] = path

        if not numbered:
            raise FileNotFoundError(
                f"No checkpoints matching '{pattern}' were found in '{log_dir}'. "
                "Train for longer, or save checkpoints more often."
            )
        return numbered[max(numbered)]

    def save_cfg(self, cfg: Any) -> None:
        """
        Save the training configuration to the log folder, and set `cfg`.

        Save it before the training library starts, since some (like RSL-RL) change it as they read it.
        """
        self.cfg = cfg
        with open(self.log_dir / self.CONFIG_FILENAME, "wb") as f:
            pickle.dump([cfg], f)
