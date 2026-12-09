from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from deprecated import deprecated, deprecated_params
from genesis.utils.geom import inv_quat

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.base import BaseManager
from genesis_forge.managers.config import ConfigItem, ConfigItemDict, MdpFn
from genesis_forge.utils import (
    VelocityFrame,
    entity_ang_vel,
    entity_lin_vel,
    entity_projected_gravity,
)

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity


class ResetConfigFn(Protocol):
    """
    Simple function called during the reset of the entity.

    Args:
        env: the environemnt
        entity: The robot entity that is being reset
        envs_idx: The environment ids for which the entity is to be reset.
        **params: Other args that are provided by the dict "params" value

    Return:
        result: torch.Tensor, shape (n_envs, 1)
    """

    def __call__(
        self,
        env: GenesisEnv,
        entity: RigidEntity,
        env_ids: torch.Tensor,
        *params: Any,
        **kwargs: Any,
    ) -> None: ...


class EntityResetConfig(ConfigItemDict):
    """Defines an entity reset item."""

    fn: ResetConfigFn | MdpFn
    """
    Function, or class function, that will be called on reset.

    Args:
        env: The environment instance.
        entity: The entity instance.
        envs_idx: The environment ids for which the entity is to be reset.
        **params: Additional parameters to pass to the function from the params dictionary.
    """


@deprecated(
    reason="Pass the entity to your MDP functions as 'entity', and move an 'on_reset' "
    "config to the EventManager"
)
class EntityManager(BaseManager):
    """
    Deprecated. Pass the entity itself to an MDP function, as ``entity``, and move an
    ``on_reset`` config to the :class:`EventManager`.

    This manager cached an entity's base-frame values for the MDP functions that read
    them. Those values are cheap enough to compute on demand that the cache was not worth
    maintaining, so the functions read the entity directly::

        class MyEnv(ManagedEnvironment):
            def config(self):
                self.reward_manager = RewardManager(
                    self,
                    cfg={
                        "velocity": {
                            "weight": 1.0,
                            "fn": rewards.command_tracking_lin_vel(
                                entity=self.robot,
                                command_manager=self.velocity_command,
                            ),
                        },
                    },
                )

    Args:
        env: The environment instance.
        entity: The entity to manage.
        on_reset: Deprecated. Reset configuration for the entity. Use the
                  :class:`EventManager` ``on_reset`` config instead.
    """

    @deprecated_params(
        "on_reset", reason="Use the EventManager's 'on_reset' config instead"
    )
    def __init__(
        self,
        env: GenesisEnv,
        entity: RigidEntity,
        on_reset: dict[str, EntityResetConfig] | None = None,
    ):
        super().__init__(env, type="entity")
        if hasattr(env, "add_entity_manager"):
            env.add_entity_manager(self)

        self.entity: RigidEntity = entity

        # Wrap config items
        on_reset = on_reset if on_reset is not None else {}
        self.on_reset: dict[str, ConfigItem] = {}
        for name, cfg in on_reset.items():
            self.on_reset[name] = ConfigItem(cfg, env)

    """
    Properties
    """

    @property
    def base_pos(self) -> torch.Tensor:
        """
        The position of the entities base link.
        """
        return cast(torch.Tensor, self.entity.get_pos())

    @property
    def base_quat(self) -> torch.Tensor:
        """
        The quaternion of the entity's base link.
        """
        return cast(torch.Tensor, self.entity.get_quat())

    @property
    def inv_base_quat(self) -> torch.Tensor:
        """
        The inverse of the entity's base link quaternion.
        """
        return inv_quat(self.base_quat)

    """
    Helpers
    """

    def get_projected_gravity(self) -> torch.Tensor:
        """
        The projected gravity of the entity's base link, in the entity's local frame.
        """
        return entity_projected_gravity(self.entity)

    def get_linear_velocity(self, frame: VelocityFrame = "base") -> torch.Tensor:
        """
        The linear velocity of the entity's base link, in the frame `frame` names.

        Args:
            frame: `"base"` for the base link's own frame, or `"heading"` for one that
                   turns with the entity's heading but stays level with the ground.
        """
        return entity_lin_vel(self.entity, frame)

    def get_angular_velocity(self, frame: VelocityFrame = "base") -> torch.Tensor:
        """
        The angular velocity of the entity's base link, in the frame `frame` names.

        Args:
            frame: `"base"` for the base link's own frame, or `"heading"` for one that
                   turns with the entity's heading but stays level with the ground.
        """
        return entity_ang_vel(self.entity, frame)

    """
    Operations.
    """

    def build(self):
        """
        Build the entity manager.
        """
        # Build reset function classes
        for cfg in self.on_reset.values():
            self._build_reset_item(cfg)

    def reset(self, envs_idx: torch.Tensor | None = None):
        """
        Call all deprecated ``on_reset`` functions.
        """
        if not self.enabled or not self.on_reset:
            return
        if envs_idx is None:
            envs_idx = self.env.all_envs_idx

        for name, cfg in self.on_reset.items():
            try:
                cfg.execute(envs_idx=envs_idx)
            except Exception as e:
                print(f"Error resetting entity with config: '{name}'")
                raise e  # noqa

    """
    Implementation
    """

    def _build_reset_item(self, cfg: ConfigItem):
        """
        Build a deprecated ``on_reset`` item.

        An event function takes the entity as a param, so this manager's entity fills it
        in when the config left it out, rather than being passed at every call. A plain
        function still receives ``entity`` as a keyword argument, the way it always has.
        """
        fn = cfg.fn
        if not isinstance(fn, MdpFn):
            cfg.build(entity=self.entity)
            return

        if "entity" in fn._param_names() and getattr(fn, "entity", None) is None:
            # Set before the first build, so this does not trigger a rebuild
            object.__setattr__(fn, "entity", self.entity)
        cfg.build()
