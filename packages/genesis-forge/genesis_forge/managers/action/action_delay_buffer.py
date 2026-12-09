import torch
from deprecated import deprecated

from genesis_forge.managers.delay_buffer import DelayBuffer


@deprecated(reason="Use DelayBuffer")
class ActionDelayBuffer(DelayBuffer):
    """
    ActionDelayBuffer has been replaced by DelayBuffer.
    This is now a lightweight wrapper around it, so older code still works.
    """

    def build(
        self, num_envs: int, size: int | None = None, num_actions: int | None = None
    ):
        """Takes the width as ``size``, or as 1.2's ``num_actions``."""
        width = size if size is not None else num_actions
        if width is None:
            raise TypeError("build() needs num_actions (or size)")
        super().build(num_envs, width)

    def push(self, values: torch.Tensor) -> torch.Tensor:
        delayed = super().push(values)
        return delayed if delayed is values else delayed.clone()


__all__ = ["ActionDelayBuffer"]
