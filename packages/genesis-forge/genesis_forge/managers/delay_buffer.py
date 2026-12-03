from __future__ import annotations

import genesis as gs
import numpy as np
import torch


class DelayBuffer:
    """
    Delays a per-environment value by a whole number of steps, to emulate latency:
    an action reaching the actuator late, or a sensor reading reaching the policy late.

    Each step, :meth:`push` records the new values and returns the ones from ``delay``
    steps ago. The delay is either one int for every environment, or a ``(min, max)``
    range each environment draws from on build and on every reset.

    Until an environment has ``delay`` steps of history, after build or a reset, it
    repeats the first values pushed. Zeros wouldn't work here, since zero might not be
    a real sensor reading, and a zero action could send a joint far from where it is.

    This only runs in simulation, and isn't added to the deployment bundle, since it's
    just simulating the latency your real robot already has.

    Used by the action managers' ``delay_step`` and an observation entry's ``delay``.

    Args:
        delay_step: Steps to delay by: an int, or a ``(min, max)`` range that each
            environment draws its own delay from.

    Example::

        delay = DelayBuffer((0, 2))
        delay.build(num_envs=1024, size=12)

        # Each step
        actions = delay.push(actions)

        # On reset
        delay.reset(envs_idx)
    """

    def __init__(self, delay_step: int | tuple[int, int] = 0):
        self._range = self._normalize_range(delay_step)

        # The values from the last `max + 1` steps, one slot per step. None before
        # build, or when there's no delay, so push() and reset() check it first.
        self._history: torch.Tensor | None = None

        # Slot in `_history` holding the most recent step's values
        self._current_slot = 0

        # Each env's delay, created by build()
        self._delay_steps: torch.Tensor | None = None

        # Envs built or reset since the last push, whose whole history the next push
        # fills
        self._fill_idx: torch.Tensor | None = None

        # The rest are created by build(). They're only declared here, not set to
        # None, so they're typed as tensors.
        self._output: torch.Tensor

        # A 2D view of the history, used as a quick lookup of every env's delayed
        # values, each from its own history slot.
        # shape: (num_slots * num_envs, size)
        self._flat_history: torch.Tensor

        # Used to look up every env's delayed values in _flat_history, for the newest
        # slot.
        # shape: (num_slots, num_envs)
        self._read_index: torch.Tensor

    @staticmethod
    def _normalize_range(delay_step: int | tuple[int, int]) -> tuple[int, int]:
        """Turn a `delay_step` argument into an inclusive ``(min, max)`` range of whole steps.

        A bare int is a fixed delay, so it becomes ``(n, n)``.

        Raises:
            ValueError: The delay is negative, not a whole number of steps, or the
                range's minimum exceeds its maximum.
        """
        if isinstance(delay_step, (tuple, list)):
            if len(delay_step) != 2:
                raise ValueError(
                    f"delay must be an int or a (min, max) tuple, got {delay_step!r}."
                )
            low, high = delay_step
        else:
            low = high = delay_step

        for value in (low, high):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(
                    f"delay must be a whole number of steps, got {value!r}."
                )
            if value < 0:
                raise ValueError(f"delay cannot be negative, got {value!r}.")
        if low > high:
            raise ValueError(
                f"delay range minimum {low} is greater than its maximum {high}."
            )
        return int(low), int(high)

    """
    Properties
    """

    @property
    def range(self) -> tuple[int, int]:
        """The inclusive ``(min, max)`` delay, in steps. Both ends match for an int."""
        return self._range

    @property
    def enabled(self) -> bool:
        """Whether there's any delay. If not, :meth:`push` returns its input untouched."""
        return self._range[1] > 0

    @property
    def delay_steps(self) -> torch.Tensor:
        """
        Each environment's current delay in steps, shape ``(num_envs,)``, from build
        on. Redrawn on reset. Useful as a privileged observation for an asymmetric
        critic.

        Raises:
            RuntimeError: The buffer hasn't been built yet.
        """
        if self._delay_steps is None:
            raise RuntimeError("delay_steps is only available after build().")
        return self._delay_steps

    """
    Lifecycle Operations
    """

    def build(self, num_envs: int, size: int):
        """
        Allocate the history and draw every environment's delay.

        Args:
            num_envs: The number of environments.
            size: The width of each environment's value.
        """
        self._delay_steps = torch.zeros(num_envs, dtype=torch.long, device=gs.device)
        self._current_slot = 0
        self._fill_idx = None
        if not self.enabled:
            self._history = None
            return
        num_slots = self._range[1] + 1
        self._history = torch.zeros((num_slots, num_envs, size), device=gs.device)
        self._flat_history = self._history.view(num_slots * num_envs, size)
        self._output = torch.zeros((num_envs, size), device=gs.device)
        self._read_index = torch.zeros(
            (num_slots, num_envs), dtype=torch.long, device=gs.device
        )
        all_envs = torch.arange(num_envs, dtype=torch.long, device=gs.device)
        self._sample(all_envs)
        self._fill_idx = all_envs

    def push(self, values: torch.Tensor) -> torch.Tensor:
        """
        Record this step's values and return the delayed ones.

        The returned tensor is reused by the next call, so copy it if you need to
        keep it.

        Args:
            values: This step's values, shape ``(num_envs, size)``.

        Returns:
            The values from `delay_steps` steps ago, shape ``(num_envs, size)``. With
            no delay, `values` itself.
        """
        if self._history is None:
            return values
        self._current_slot = (self._current_slot + 1) % self._history.shape[0]
        self._history[self._current_slot] = values
        if self._fill_idx is not None:
            self._history[:, self._fill_idx] = values[self._fill_idx]
            self._fill_idx = None
        torch.index_select(
            self._flat_history,
            0,
            self._read_index[self._current_slot],
            out=self._output,
        )
        return self._output

    def reset(self, envs_idx: torch.Tensor):
        """
        Drop the reset environments' queued values, so the next push fills their
        history, and draw them a new delay.

        Args:
            envs_idx: The environments to reset, as indices or a bool mask.
        """
        if self._history is None:
            return
        envs_idx = torch.as_tensor(envs_idx, device=gs.device)
        if envs_idx.dtype == torch.bool:
            envs_idx = envs_idx.nonzero().squeeze(-1)
        envs_idx = envs_idx.long()
        self._sample(envs_idx)
        if self._fill_idx is None:
            self._fill_idx = envs_idx
        else:
            self._fill_idx = torch.cat((self._fill_idx, envs_idx))

    def _sample(self, envs_idx: torch.Tensor):
        """
        Draw each of `envs_idx` a new delay from `range`, and update its read index.

        Args:
            envs_idx: Indices of the environments, as a long tensor.
        """
        assert self._delay_steps is not None
        low, high = self._range
        if low == high:
            self._delay_steps[envs_idx] = high
        else:
            self._delay_steps[envs_idx] = torch.randint(
                low, high + 1, (len(envs_idx),), device=gs.device
            )

        # The slot an env reads lags the current one by its delay, wrapping around
        num_slots, num_envs = self._read_index.shape
        slots = torch.arange(num_slots, device=gs.device).unsqueeze(1)
        delayed_slots = (slots - self._delay_steps[envs_idx]) % num_slots
        self._read_index[:, envs_idx] = delayed_slots * num_envs + envs_idx
