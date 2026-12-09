import inspect
import math
from types import MappingProxyType
from typing import Any

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.delay_buffer import DelayBuffer

from .config_item_dict import ConfigItemDict
from .mdp_fn import MdpFn

_NO_PARAMS = MappingProxyType({})
"""Read-only stand-in for the params of an MdpFn, whose params live on the instance."""


class ConfigItem:
    """
    A config item for a manager config.

    The manager config dict values get wrapped in this class, which drives the lifecycle
    of the executing function, params, and any build steps that might be necessary.
    """

    def __init__(self, cfg: ConfigItemDict, env: GenesisEnv):
        self._env = env
        self._entity = None
        self._kwargs = {}
        self._built = False

        self._cfg = cfg
        self._fn = cfg["fn"]
        params = cfg.get("params", {}) or {}

        self._is_mdp_class_fn = isinstance(self._fn, MdpFn)

        # A class constructor, not an instance, was passed as the function.
        if inspect.isclass(self._fn):
            # This is an MdpFn subclass
            if issubclass(self._fn, MdpFn):
                param_string = ", ".join(f"{k}=..." for k in params) or "..."
                raise TypeError(
                    f"{self._fn.__name__} must be constructed, not passed as a class. "
                    f"Use {self._fn.__name__}({param_string})"
                )
            # Any other class
            raise TypeError(
                f"{self._fn.__name__} is a class constructor, not a callable instance. "
                "If this is a subclass of MdpFnClass or ResetMdpFnClass, it must be "
                "converted to an MdpFn subclass with keyword-only dataclass fields."
            )

        # Cannot pass params to a MdpFn instance
        if self._is_mdp_class_fn:
            if params:
                raise ValueError(
                    f"{type(self._fn).__name__} declares its params as fields, so the "
                    f"config 'params' dict must be empty. Pass {sorted(params)!r} to "
                    f"the constructor instead: {type(self._fn).__name__}(...)"
                )
            self._params = _NO_PARAMS
        else:
            self._params = dict(params)

    """
    Properties
    """

    @property
    def fn(self):
        """The callable for this config item."""
        return self._fn

    @property
    def is_mdp_class_fn(self) -> bool:
        """Whether ``fn`` is a constructed :class:`MdpFn` instance."""
        return self._is_mdp_class_fn

    @property
    def params(self):
        """
        The params provided for the function.

        Empty for an :class:`MdpFn`, whose params are typed fields on the instance --
        read and write them there (``cfg.fn.target_height``) to get type checking.
        """
        return self._params

    @params.setter
    def params(self, params: dict):
        """Overwrite all params at once, rebuilding once."""
        if self._is_mdp_class_fn:
            self._fn.update(**params)
            return
        self._params = dict(params)

    """
    Lifecycle Operations
    """

    def build(self, **kwargs: Any):
        """
        Prepare the function or MdpFn class for training.

        Args:
            **kwargs: Additional context injected by the manager to any MdpFn class.
                      For example, the entity manager passes ``entity`` here.
        """
        self._kwargs = kwargs
        if self._is_mdp_class_fn:
            self._fn.context(self._env, **kwargs)
            self._fn.safe_build()
        self._built = True

    def reset(self, envs_idx: torch.Tensor):
        """
        Reset the function for the given environments.
        No-op if the function is a plain function, or has not been built yet.
        """
        if self._built and self._is_mdp_class_fn:
            self._fn.reset(envs_idx)

    def execute(self, **kwargs: Any) -> Any:
        """
        Call the function, passing along the build-time context and params.

        Args:
            **kwargs: Additional per-call arguments. For example, the entity manager
                      passes ``envs_idx`` here for a reset function.

        Returns:
            Whatever the function returns.
        """
        return self._fn(self._env, **self._kwargs, **kwargs, **self._params)


class GatedConfigItem(ConfigItem):
    """
    A config item that can be switched off per environment by a ``when`` condition.

    ``when`` is a plain function of the env, or a constructed :class:`MdpFn`, returning
    a boolean tensor of shape ``(num_envs,)``. The item's function still runs every
    step; the manager zeroes its result where the condition is false.
    """

    def __init__(self, cfg: dict, env: GenesisEnv):
        super().__init__(cfg, env)
        self._when = cfg.get("when", None)
        if inspect.isclass(self._when):
            raise TypeError(
                f"when={self._when.__name__} must be constructed, not passed as a class. "
                f"Use {self._when.__name__}(...)"
            )

    @property
    def is_gated(self) -> bool:
        """Whether this item has a ``when`` condition."""
        return self._when is not None

    def build(self, **kwargs: Any):
        super().build(**kwargs)
        if isinstance(self._when, MdpFn):
            self._when.context(self._env)
            self._when.safe_build()

    def reset(self, envs_idx: torch.Tensor):
        super().reset(envs_idx)
        if self._built and isinstance(self._when, MdpFn):
            self._when.reset(envs_idx)

    def evaluate_when(self) -> torch.Tensor | None:
        """
        Evaluate the ``when`` condition.

        Returns:
            Boolean tensor of shape ``(num_envs,)``, True where the item is active.
            None if the item has no ``when`` condition.
        """
        if self._when is None:
            return None
        mask = self._when(self._env)
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError(
                f"'when' must return a bool tensor, got {getattr(mask, 'dtype', type(mask))}"
            )
        if mask.shape != (self._env.num_envs,):
            raise ValueError(
                f"'when' must return shape ({self._env.num_envs},), got {tuple(mask.shape)}"
            )
        return mask


class TerminationConfigItem(GatedConfigItem):
    """
    A config item for a termination condition.
    """

    def __init__(self, cfg: dict, env: GenesisEnv):
        super().__init__(cfg, env)
        self.time_out = cfg.get("time_out", False)


class RewardConfigItem(GatedConfigItem):
    """
    A config item for a reward condition.
    """

    def __init__(self, cfg: dict, env: GenesisEnv):
        super().__init__(cfg, env)
        self.weight = cfg.get("weight", 0.0)

    def increment_weight(self, increment: float, limit: float | None = None):
        """
        Increment the weight value by the given amount.

        Args:
            increment: The amount to increment the weight by (+/-).
            limit: Do not set the value beyond this limit.
        """
        self.weight = directional_clamp(self.weight + increment, increment, limit)
        return self.weight

    def increment_param(self, param: str, increment: float, limit: float | None = None):
        """
        Increment a float parameter value by the given amount.

        Args:
            param: The parameter to increment.
            increment: The amount to increment the parameter by (+/-).
            limit: Do not set the value beyond this limit.
        """
        # Get value
        if self._is_mdp_class_fn:
            if param not in self._fn._param_names():
                raise AttributeError(
                    f"{type(self._fn).__name__} has no param '{param}'. "
                    f"Declared params: {sorted(self._fn._param_names())!r}"
                )
            value = getattr(self._fn, param)
        else:
            value = self.params[param]

        # Increment
        value = directional_clamp(value + increment, increment, limit)

        # Update value
        if self._is_mdp_class_fn:
            setattr(self._fn, param, value)
        else:
            self.params[param] = value

        return value


class ObservationConfigItem(ConfigItem):
    """
    A config item for an observation condition.
    """

    def __init__(self, cfg: dict, env: GenesisEnv):
        super().__init__(cfg, env)
        self.delay = DelayBuffer(cfg.get("delay", 0))
        self.scale = cfg.get("scale", 1.0)
        self.noise = cfg.get("noise", None)
        self.clip = self._validated_clip(cfg.get("clip", None))

        # Deployment metadata. Inert during training; recorded into the bundle so
        # the robot-side listing says what each value means and where it comes from.
        self.description = cfg.get("description", None)
        self.units = cfg.get("units", None)

    @property
    def is_padding(self) -> bool:
        """Whether this entry is padding, which is always zeros."""
        return getattr(self.fn, "is_padding", False)

    def reset(self, envs_idx: torch.Tensor):
        """Reset the function, and clear the delayed values queued for these environments."""
        super().reset(envs_idx)
        self.delay.reset(envs_idx)

    @staticmethod
    def _validated_clip(clip) -> tuple[float, float] | None:
        """A ``(min, max)`` pair of finite floats, or None for no clipping.

        Checked when the config is read rather than on the first step, so a typo
        such as ``"clip": 100.0`` is reported where it was written. Infinite bounds
        are refused too: one side unbounded is spelled with a generous finite number,
        which the deployment bundle can carry as plain JSON.
        """
        if clip is None:
            return None
        try:
            low, high = clip
            low, high = float(low), float(high)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"clip must be a (min, max) pair of numbers, got {clip!r}"
            ) from error
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError(
                f"clip bounds must be finite, got {clip!r}. Use a generous finite "
                f"bound for a side that should effectively stay open."
            )
        if not low < high:
            raise ValueError(f"clip must satisfy min < max, got {clip!r}")
        return (low, high)


def directional_clamp(
    value: float, increment: float, limit: float | None = None
) -> float:
    """Clamp an incremented value to `limit`, in whichever direction it moved."""
    if limit is None:
        return value
    return min(value, limit) if increment > 0 else max(value, limit)
