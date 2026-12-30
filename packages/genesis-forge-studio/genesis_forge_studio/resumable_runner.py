"""RSL-RL's runner, with checkpoints that a run can go on training from."""

from __future__ import annotations

from pathlib import Path

from rsl_rl.runners import OnPolicyRunner
from torch.utils.tensorboard import SummaryWriter

from .checkpoints import require_safe_checkpoint


class ResumableRunner(OnPolicyRunner):
    """
    Saves the curriculum's progress in each checkpoint, along with the policy and optimizer.
    Without it, a resumed run would start its curriculum over.
    """

    def save(self, path: str, infos: dict | None = None) -> None:
        states = [curriculum.state_dict() for curriculum in self._curricula]
        super().save(path, {**(infos or {}), "curricula": states})

    def resume(self, checkpoint: Path) -> int:
        """
        Go back to where a checkpoint was saved. Call it before the first step.

        Returns:
            The iteration that training goes on from.

        Raises:
            ValueError: If loading the checkpoint could run code, or it can't be read.
        """
        require_safe_checkpoint(checkpoint)
        infos = self.load(str(checkpoint), map_location=str(self.device)) or {}
        next_iteration = self.current_learning_iteration + 1
        self.env.unwrapped.iteration = next_iteration
        # A checkpoint from an older version of the studio has no curricula
        for curriculum, state in zip(
            self._curricula, infos.get("curricula", []), strict=False
        ):
            curriculum.load_state_dict(state)
        # Start the episodes again, now that the curriculum has its values back
        self.env.reset()
        self._drop_later_metrics(next_iteration)
        return next_iteration

    @property
    def _curricula(self) -> list:
        return self.env.unwrapped.managers["curriculum"]

    def _drop_later_metrics(self, iteration: int) -> None:
        """
        The run may have trained past its checkpoint, and logged iterations that it's about to
        train again. This tells TensorBoard to forget them, so each is only charted once.
        """
        SummaryWriter(self.logger.log_dir, purge_step=iteration).close()
