"""The curriculum function that moves environments between terrain levels."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import CurriculumMdpFn, MdpFn

if TYPE_CHECKING:
    from genesis_forge.managers.terrain_manager import TerrainManager


@dataclass(kw_only=True, eq=False)
class terrain_level(CurriculumMdpFn):
    """
    Move each environment up or down a list of terrain levels when its episode ends,
    based on how well it did.

    The levels come from the ``level`` of each subterrain in your `TerrainLayout`, lowest
    first. Several subterrains can share a level, and an environment is placed on one of
    them at random for each episode.

    Every environment starts on ``start_level``. When its episode ends, it moves up a level
    if ``promote`` is true, and down a level if ``demote`` is true or the episode was
    terminated. If it should move both up and down, it moves down.

    An environment that moves past the top level starts again on a random level, so the
    policy keeps practicing the easier ones.

    Pass `subterrain` to `reset.subterrain_center`, so each environment is placed at the
    center of its level's subterrain.

    Example - Move up when the robot follows its command well::

        self.terrain_curriculum = curriculum.terrain_level(
            terrain_manager=self.terrain_manager,
            promote=curriculum.reward_at_least(reward="linear_velocity", threshold=0.8),
            demote=curriculum.reward_below(reward="linear_velocity", threshold=0.5),
        )

    Then place the robot with an ``on_reset`` event::

        "position": {
            "fn": reset.subterrain_center(
                terrain_manager=self.terrain_manager,
                subterrain=self.terrain_curriculum.subterrain,
            ),
        },

    Args:
        terrain_manager: The terrain manager, for a terrain from a `TerrainLayout`.
        promote: A condition of ``(env, envs_idx)`` that is true where an environment
                 should move up.
        demote: A condition of ``(env, envs_idx)`` that is true where an environment
                should move down.
        demote_terminated: Move an environment down when its episode was terminated, like
                           when the robot falls. Any termination without ``time_out: True``
                           counts, so if you also end an episode when the robot reaches a
                           goal, set this to False and use ``demote`` instead.
        start_level: The level every environment starts on. Defaults to the lowest.

    Tags: terrain
    """

    terrain_manager: TerrainManager
    promote: Callable[..., torch.Tensor] | MdpFn
    demote: Callable[..., torch.Tensor] | MdpFn | None = None
    demote_terminated: bool = True
    start_level: int | None = None

    def build(self):
        subterrain_levels = self.terrain_manager.subterrain_levels
        if subterrain_levels is None:
            raise ValueError(
                "terrain_level needs a terrain from a TerrainLayout, since it reads the "
                "level of each subterrain from there"
            )
        layout_levels = sorted(set(subterrain_levels))
        if len(layout_levels) < 2:
            raise ValueError(
                f"Every subterrain is on level {layout_levels[0]}, so there's nothing to "
                "move between. Give each subterrain its level, like "
                "terrain.RandomUniform(level=1, ...)."
            )
        start_level = layout_levels[0] if self.start_level is None else self.start_level
        if start_level not in layout_levels:
            raise ValueError(
                f"start_level must be one of the levels {layout_levels}, got {start_level}"
            )

        # Levels can skip numbers, like 1, 3, 6, so each environment keeps its index in
        # this list, and moves up or down by one
        self._layout_levels = torch.tensor(layout_levels, device=gs.device)

        # Which subterrains are on each level. Shape is (num_levels, num_subterrains).
        self._is_on_level = self._layout_levels[:, None] == torch.tensor(
            subterrain_levels, device=gs.device
        )

        # Build the conditions, since they aren't in a manager's config
        for condition in (self.promote, self.demote):
            if isinstance(condition, MdpFn):
                condition.context(self.env)
                condition.safe_build()
        self._termination_manager = getattr(self.env, "managers", {}).get("termination")

        # The levels survive a param change, so training carries on from where it got to
        if not hasattr(self, "_level_idx"):
            self._level_idx = torch.full(
                (self.env.num_envs,),
                layout_levels.index(start_level),
                device=gs.device,
                dtype=torch.long,
            )
        self._subterrain = self._sample_subterrains(self._level_idx)

    @property
    def level(self) -> torch.Tensor:
        """The level number of each environment. Shape is (num_envs,)."""
        return self._layout_levels[self._level_idx]

    def subterrain(self) -> torch.Tensor:
        """
        The subterrain index each environment is placed on, for its level. Shape is
        (num_envs,).

        Pass this method to `reset.subterrain_center`'s ``subterrain``, which
        calls it on every reset.
        """
        return self._subterrain

    def reset(self, envs_idx: torch.Tensor) -> None:
        # The conditions are only called from here, so they're reset from here too
        for condition in (self.promote, self.demote):
            if isinstance(condition, MdpFn):
                condition.reset(envs_idx)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor) -> None:
        up = self.promote(env, envs_idx=envs_idx)
        down = torch.zeros_like(up)
        if self.demote is not None:
            down = down | self.demote(env, envs_idx=envs_idx)
        if self.demote_terminated and self._termination_manager is not None:
            down = down | self._termination_manager.terminated[envs_idx]

        # Move up or down one level, but not below the lowest
        level_idx = self._level_idx[envs_idx] + torch.where(down, -1, up.long())
        level_idx = level_idx.clamp(min=0)

        # Past the top level, start again on a random level
        num_levels = len(self._layout_levels)
        random_idx = torch.randint_like(level_idx, num_levels)
        level_idx = torch.where(level_idx < num_levels, level_idx, random_idx)

        self._level_idx[envs_idx] = level_idx
        self._subterrain[envs_idx] = self._sample_subterrains(level_idx)

    def logging_values(self) -> dict[str, float | torch.Tensor]:
        level = self.level.float()
        return {"level_mean": level.mean(), "level_max": level.max()}

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"level_idx": self._level_idx}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        level_idx = state["level_idx"].to(gs.device)
        # With another number of environments or levels, the saved ones can't be used
        fits = level_idx.shape == self._level_idx.shape
        if not fits:
            return
        has_level_for_each = bool(level_idx.max() < len(self._layout_levels))
        if not has_level_for_each:
            return
        self._level_idx = level_idx.clone()
        self._subterrain = self._sample_subterrains(self._level_idx)

    def _sample_subterrains(self, level_idx: torch.Tensor) -> torch.Tensor:
        """Pick a random subterrain on each of these levels."""
        choices = self._is_on_level[level_idx].float()
        return torch.multinomial(choices, num_samples=1).squeeze(1)
