from __future__ import annotations

from typing import Any, NotRequired, Protocol

import genesis as gs
import numpy as np
import torch
from gymnasium import spaces

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.base import BaseManager
from genesis_forge.managers.config import ConfigItemDict, ObservationConfigItem


class ObservationFn(Protocol):
    def __call__(
        self, env: GenesisEnv, *params: Any, **kwargs: Any
    ) -> torch.Tensor: ...


class ObservationConfig(ConfigItemDict):
    """Defines an observation item."""

    fn: ObservationFn
    """Function that will be called to generate an observation, returning a value for each environment."""

    delay: NotRequired[int | tuple[int, int]]
    """Steps to delay this observation by, to emulate sensor latency: an int, or a
    ``(min, max)`` range each environment draws from on build and on every reset.
    Applied before noise, clip and scale, and only in simulation. See `DelayBuffer`."""

    scale: NotRequired[float | None]
    """The scale to apply to the observation, after noise. If None, no scale will be applied."""

    noise: NotRequired[float | None]
    """The noise scale to add to the observation, in the raw units `fn` returns (before
    `scale` is applied) -- so this should match the real sensor's own measurement noise,
    independent of whatever scale is chosen for the policy. If None, no noise will be added.
    This will randomly choose a number between -1 and 1, multiply it by the noise scale, and add the result to the observation values."""

    clip: NotRequired[tuple[float, float] | None]
    """``(min, max)`` bounds the observation is clamped to, after noise and before
    `scale`. If None, no clipping.

    This is a guard, not a normalizer, to prevent a physics blow-up from passing an
    ``inf`` or NaN into the RL library and corrupting every environment's actions.
    Make the bounds several times wider than any value a healthy simulation produces,
    so they never shape what the policy learns and only catch a simulation that has come apart.
    """

    description: NotRequired[str | None]
    """Human-readable description of what this value is, recorded into the deployment
    bundle so whoever wires up the robot knows what to feed in. Optional, but the
    first thing someone reads when connecting real sensors."""

    units: NotRequired[str | None]
    """Units this observation is expressed in (for example ``"rad/s"``), recorded into
    the deployment bundle. Wrong units are a classic sim-to-real failure, and naming
    them here is the cheapest guard against it."""


def _deployable_scale(name: str, scale: Any) -> float:
    """A scale a bundle can carry, or a clear refusal.

    The manifest holds one number per entry. Scaling in `_perform_observation` is
    a plain multiply, so a tensor or a per-dimension list works there and would
    reach here intact -- and `float()` would raise something unhelpful about
    sequences rather than saying what to do about it.
    """
    if scale is None:
        return 1.0
    try:
        return float(scale)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Observation '{name}' has a per-element scale ({type(scale).__name__}), "
            f"which a bundle cannot express -- the manifest records one scale per "
            f"entry. Fold the per-element factors into the observation function and "
            f"leave the entry's scale a single number, or split the entry."
        ) from error


class ObservationManager(BaseManager):
    """
    Defines the observations and observation space for the environment.

    Args:
        env: The environment.
        cfg: The configuration for the observation manager.
        name: The name to categorize the observations under, generally used for asymmetrical RL.
              It's required to have one observation manager named "policy".
        noise: The default range of random noise to add to observations that don't set
               their own. Applied in the raw units each `fn` returns, before `scale`.
        history_len: The number of previous observations to include in the observation.

    Example with ManagedEnvironment::

        class MyEnv(ManagedEnvironment):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

            config(self):
                ObservationManager(
                    self,
                    cfg={
                        "velocity_cmd": {"fn": self.velocity_command.observation},
                        "robot_ang_vel": {
                            "fn": utils.entity_ang_vel,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_lin_vel": {
                            "fn": utils.entity_lin_vel,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_projected_gravity": {
                            "fn": utils.entity_projected_gravity,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_dofs_position": {
                            "fn": self.action_manager.get_dofs_position,
                            "noise": 0.01,
                        },
                        "actions": {"fn": lambda: env.actions},
                    },
                )

    Example using the observation manager directly::

        class MyEnv(GenesisEnv):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

                self.observation_manager = ObservationManager(
                    self,
                    cfg={
                        "velocity_cmd": {"fn": self.velocity_command.observation},
                        "robot_ang_vel": {
                            "fn": utils.entity_ang_vel,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_lin_vel": {
                            "fn": utils.entity_lin_vel,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_projected_gravity": {
                            "fn": utils.entity_projected_gravity,
                            "params": {"entity": self.robot},
                            "noise": 0.1,
                        },
                        "robot_dofs_position": {
                            "fn": self.action_manager.get_dofs_position,
                            "noise": 0.01,
                        },
                        "actions": {"fn": lambda: env.actions},
                    },
                )

            @property
            observation_space(self):
                return self.obs_manager.observation_space

            def build(self):
                super().build()
                self.obs_manager.build()

            def step(self, actions: torch.Tensor):
                super().step(actions)

                # ... step logic ...

                obs = self.observation_manager.observation()
                return obs, rewards, terminations, timeouts, info

            def reset(self, envs_idx: torch.Tensor | Sequence[int] | None = None):
                super().reset(envs_idx)

                # ... reset logic ...

                obs = self.observation_manager.observation()
                return obs, info

    """

    def __init__(
        self,
        env: GenesisEnv,
        cfg: dict[str, ObservationConfig],
        name: str = "policy",
        history_len: int | None = None,
        noise: float | None = None,
    ):
        super().__init__(env, "observation")
        self._name = name
        self.cfg = cfg
        self.noise = noise
        self._observation_size = 1
        self._observation_space = None
        self._entry_sizes: dict[str, int] = {}

        if history_len is not None and history_len < 1:
            raise ValueError("history_len must be greater than 0")
        self._history_len = history_len if history_len is not None else 1
        self._history = []

        # Only used for the NaN/inf check: a copy of each delayed entry's new value,
        # checked before it goes into the delay, so a bad value is caught on the step
        # it happens, not steps later when it comes out.
        self._finite_check_before_delay: dict[str, torch.Tensor] = {}

        # Wrap config items
        self.cfg: dict[str, ObservationConfigItem] = {}
        for cfg_name, item in cfg.items():
            try:
                self.cfg[cfg_name] = ObservationConfigItem(item, env)
            except ValueError as error:
                raise ValueError(f"Observation '{cfg_name}': {error}") from error

    """
    Properties
    """

    @property
    def name(self) -> str:
        """
        The name to categorize the observations under
        This is generally used for asymmetrical RL and it's required to have
        one observation manager named "policy".
        """
        return self._name

    @property
    def observation_space(self) -> spaces.Space:
        """The observation space."""
        return self._observation_space

    @property
    def item_sizes(self) -> dict[str, int]:
        """
        How many values each observation item adds to one step's observations, by name,
        in the order they're laid out. Empty until the manager is built.
        """
        return dict(self._entry_sizes)

    """
    Public methods
    """

    def build(self):
        """
        Determine the observation space and setup the buffers.
        """
        if not self.enabled:
            self._observation_size = 1
            self._observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(1,),
                dtype=np.float32,
            )
            return

        # Setup observation functions and the observation space
        single_obs_size = self._setup_observation_functions()
        self._observation_size = single_obs_size * self._history_len
        self._observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._observation_size,),
            dtype=np.float32,
        )

        # Fill history buffer
        shape = (self.env.num_envs, single_obs_size)
        self._history = [
            torch.zeros(shape, device=gs.device) for _ in range(self._history_len)
        ]
        self._history_output = torch.zeros(
            (self.env.num_envs, self._observation_size),
            device=gs.device,
        )

    def reset(self, envs_idx: torch.Tensor | None = None):
        """
        Reset any stateful observation functions and clear the stacked
        observation history for the given environments.

        Args:
            envs_idx: The environment ids being reset. All environments, if None.
        """
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx

        # Reset observation functions
        for cfg in self.cfg.values():
            cfg.reset(envs_idx)

        # Clear stacked history so a fresh episode doesn't observe the previous
        # episode's final states.
        for buffer in self._history:
            buffer[envs_idx] = 0.0

    def get_observations(
        self, values: dict[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        """
        Generate current observations for all environments.

        Each call is one step: it moves the observation history and delays forward.

        Optionally, you can provide the observation values directly as a dictionary of values, and
        this method will return the formatted/scaled (without noise) tensor for the policy.
        This is useful for manual deployments or troubleshooting.

        Args:
            values: (optional) If provided, these values will be used instead of fetching observations from the config functions.
                    It's expected that this dict contains a key for every observation configuration.
                    These values will be scaled, based on the configuration, but not receive any noise.
                    This is useful for providing observations for deployment.

        Returns:
            The observations for all environments.

        Raises:
            ValueError: An observation holds a non-finite value (``inf`` or NaN),
                naming the entry and how many environments. A physics blow-up is the
                usual cause.
        """
        if not self.enabled:
            return torch.zeros(
                (self.env.num_envs, self._observation_size), device=gs.device
            )

        self._history.insert(0, self._history.pop())
        buffer = self._history[0]
        self._perform_observation(buffer, values)

        # Throw if any observation, or a value going into a delay, is non-finite. One
        # check, so the GPU syncs once.
        finite = torch.isfinite(buffer).all()
        for value in self._finite_check_before_delay.values():
            finite &= torch.isfinite(value).all()
        if not finite:
            raise self._non_finite_error(buffer)

        # Concatenate the history buffers into the pre-allocated output buffer
        # This is more performant than torch.cat()
        offset = 0
        for obs in self._history:
            size = obs.shape[1]
            self._history_output[:, offset : offset + size] = obs
            offset += size
        return self._history_output.clone()

    """
    Deployment
    """

    def get_deployment_layout(self) -> dict[str, Any]:
        """Describe this manager's observation vector for a deployment bundle.

        Captures the layout a robot needs to rebuild the policy's input: entry
        order, per-entry width, clip and scale, the history configuration, and
        whatever deployment metadata the config supplied. Training noise is deliberately
        excluded -- it exists to harden the policy, not to be replayed.

        Must be called after `build`, when entry widths are known.

        Returns:
            Plain data matching the bundle's observation layout schema.
        """
        if not self._entry_sizes:
            raise RuntimeError(
                f"Observation manager '{self.name}' has not been built, so its entry "
                f"sizes are unknown. Build the environment before exporting."
            )

        entries: list[dict[str, Any]] = []
        for name, cfg in self.cfg.items():
            size = self._entry_sizes.get(name, 0)
            if size == 0:
                # Training skips zero-width entries entirely, so the bundle must
                # not ask the robot to supply a value for one.
                continue

            entry: dict[str, Any] = {
                "name": name,
                "size": size,
                "scale": _deployable_scale(name, cfg.scale),
            }
            if cfg.clip is not None:
                entry["clip"] = [float(cfg.clip[0]), float(cfg.clip[1])]
            if cfg.description:
                entry["description"] = cfg.description
            if cfg.units:
                entry["units"] = cfg.units
            if cfg.is_padding:
                entry["padding"] = True
            entries.append(entry)

        return {
            "entries": entries,
            "history_length": self._history_len,
        }

    """
    Private methods.
    """

    def _setup_observation_functions(self) -> int:
        """Build all the observation function classes, and determine the observation space."""
        size = 0
        self._entry_sizes = {}
        for name, cfg in self.cfg.items():
            try:
                cfg.build()
                assert callable(cfg.fn), f"Observation function {name} is not callable"
                value_size = int(cfg.execute().shape[-1])
                cfg.delay.build(self.env.num_envs, value_size)
                self._entry_sizes[name] = value_size
                if value_size > 0:
                    size += value_size
            except Exception as e:
                print(f"Error generating observation for '{name}'")
                raise e  # noqa
        return size

    def _perform_observation(
        self,
        output: torch.Tensor,
        override_values: dict[str, float | torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Perform a round of observations.

        Args:
            output: The output tensor to fill with the observations.
            override_values: Values to use instead of calling each entry's function.
        """
        offset = 0
        has_overrides = override_values is not None
        self._finite_check_before_delay.clear()
        for name, cfg in self.cfg.items():
            try:
                # Get values
                if override_values is not None:
                    if name not in override_values:
                        raise ValueError(f"Value '{name}' not found in override values")
                    value = override_values[name]
                    if not isinstance(value, torch.Tensor):
                        value = torch.tensor(value, device=gs.device)
                    if value.dim() == 0:
                        value = value.expand(self.env.num_envs, 1).clone()
                else:
                    value = cfg.execute()
                    expected_size = self._entry_sizes[name]
                    if value.shape[-1] != expected_size:
                        raise ValueError(
                            f"Observation '{name}' returned {value.shape[-1]} values "
                            f"per environment, but {expected_size} when the manager "
                            f"was built. An observation's size can't change after build."
                        )
                    if cfg.delay.enabled:
                        # Clipped, since clip removes inf, so an inf it would catch
                        # shouldn't raise. The delay still gets the raw value.
                        self._finite_check_before_delay[name] = (
                            value if cfg.clip is None else torch.clamp(value, *cfg.clip)
                        )
                        value = cfg.delay.push(value)

                # Add noise, unless the value is an override or padding
                if not has_overrides and not cfg.is_padding:
                    noise = cfg.noise or self.noise
                    if noise is not None and noise != 0.0:
                        noise_value = torch.empty_like(value).uniform_(-1, 1) * noise
                        value = value + noise_value

                # Clip value
                clip = cfg.clip
                if clip is not None:
                    value = torch.clamp(value, min=clip[0], max=clip[1])

                # Apply scale
                scale = cfg.scale
                if scale is not None and scale != 1.0:
                    value = value * scale

                # Copy directly into output buffer
                value_size = value.shape[-1]
                if value_size > 0:
                    output[:, offset : offset + value_size] = value
                    offset += value_size
            except Exception as e:
                print(f"Error generating observation for '{name}'")
                raise e  # noqa
        return output

    def _non_finite_error(self, obs: torch.Tensor) -> ValueError:
        """Name every entry holding a non-finite value, with how many environments
        and whether it was inf or NaN.

        Counts rather than indices: with thousands of parallel environments a list of
        ids says nothing, while "inf in 1 of 4096" versus "NaN in 4096 of 4096" points
        at a lone physics blow-up versus something systematic. inf and NaN are also
        reported separately because clipping cures one and not the other.

        Args:
            obs: One tensor of observations, ``(num_envs, single_obs_size)``.
        """
        is_nan = torch.isnan(obs)
        is_inf = torch.isinf(obs)
        num_envs = obs.shape[0]
        culprits: list[str] = []
        offset = 0
        for name, size in self._entry_sizes.items():
            if size == 0:
                continue
            columns = slice(offset, offset + size)
            offset += size
            entry_nan, entry_inf = is_nan[:, columns], is_inf[:, columns]
            before_delay = self._finite_check_before_delay.get(name)
            if before_delay is not None:
                entry_nan = entry_nan | torch.isnan(before_delay)
                entry_inf = entry_inf | torch.isinf(before_delay)
            kinds = []
            inf_envs = int(entry_inf.any(dim=1).sum())
            nan_envs = int(entry_nan.any(dim=1).sum())
            if inf_envs:
                kinds.append(f"inf in {inf_envs} of {num_envs} envs")
            if nan_envs:
                kinds.append(f"NaN in {nan_envs} of {num_envs} envs")
            if kinds:
                culprits.append(f"'{name}' ({', '.join(kinds)})")
        return ValueError(
            f"Observation manager '{self.name}' produced non-finite values: "
            f"{'; '.join(culprits)}. This usually means the physics in those "
            f"environments blew up. If an inf reaches the RL library, it corrupts the "
            f"observation normalizer and every environment's actions become NaN a step "
            f'later. Try giving the entry a generous "clip" so inf never reaches the policy.'
        )
