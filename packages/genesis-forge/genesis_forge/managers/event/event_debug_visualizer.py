from __future__ import annotations

import math
import warnings
from typing import Any

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.utils import debug_envs_idx

from .config import DEFAULT_VISUALIZER_CONFIG, EventDebugVisualizerConfig
from .config_item import EventConfigItem


class EventDebugVisualizer:
    """
    Decides when, and in which environments, each event is drawn, and removes what was drawn
    before. The drawing itself is done by the event function's ``debug_draw`` method.

    Args:
        env: The environment instance.
        items: The events to visualize.
        cfg: The visualizer config.
    """

    def __init__(
        self,
        env: GenesisEnv,
        items: dict[str, EventConfigItem],
        cfg: EventDebugVisualizerConfig,
    ):
        self._env = env
        self._cfg: dict[str, Any] = {**DEFAULT_VISUALIZER_CONFIG, **cfg}
        # Deprecation warning for envs_idx and fps
        for name in ("envs_idx", "fps"):
            if cfg.get(name) is not None:
                warnings.warn(
                    f"The event debug visualizer's '{name}' setting is deprecated, and will "
                    "be removed in a future version.",
                    DeprecationWarning,
                    stacklevel=3,
                )
        self._items = [item for item in items.values() if item.has_debug_visualization]
        self._nodes = []
        self._built = False
        self._drawn = False

    def step(self):
        """Update which environments each event is visible in, and draw if it's time to."""
        if not self._built:
            self._build()

        for i, item in enumerate(self._items):
            active = item.active[self._envs_idx]
            started = active & ~self._active[i]
            self._remaining[i] = torch.where(
                started, self._display_steps, (self._remaining[i] - 1).clamp(min=0)
            )
            self._active[i] = active

        if self._env.step_count % self._steps_per_render == 0:
            self._render()

    def reset(self, envs_idx: torch.Tensor):
        """Remove what's drawn in these environments."""
        if not self._built:
            return
        done = torch.isin(self._envs_idx, envs_idx)
        if not done.any():
            return
        self._active[:, done] = False
        self._remaining[:, done] = 0
        self._render()

    def clear(self):
        """Remove everything that has been drawn."""
        if not self._drawn:
            return
        # Drawing every event in no environments hides its markers
        self._render(visible=torch.zeros_like(self._active))
        self._clear_nodes()
        self._drawn = False

    """
    Implementation
    """

    def _build(self):
        """Initialize on the first step, so that the visualizer can be turned on at any time."""
        env = self._env
        envs_idx = debug_envs_idx(env.scene, env.num_envs, self._cfg.get("envs_idx"))
        self._envs_idx = torch.as_tensor(envs_idx, device=gs.device, dtype=torch.long)
        fps = self._cfg.get("fps")
        self._steps_per_render = 1 if fps is None else math.ceil(1.0 / fps / env.dt)
        self._display_steps = max(1, round(self._cfg["min_display_s"] / env.dt))

        # Shape is (num events, num visualized envs)
        self._active = torch.zeros(
            (len(self._items), len(self._envs_idx)), device=gs.device, dtype=torch.bool
        )
        self._remaining = torch.zeros_like(self._active, dtype=torch.int32)
        self._built = True

    def _render(self, visible: torch.Tensor | None = None):
        """
        Draw each event in the environments it's visible in, and remove what was drawn before.

        Args:
            visible: Which visualized environments show each event, shape (num events, num
                     visualized envs). Defaults to the active events, and those still on
                     display after they ended.
        """
        if visible is None:
            visible = self._active | (self._remaining > 0)
        self._clear_nodes()
        self._drawn = True
        for item, mask in zip(self._items, visible, strict=True):
            # An event drawn in no environments hides its markers
            nodes = item.debug_draw(self._envs_idx[mask])
            self._nodes.extend(node for node in nodes if node is not None)

    def _clear_nodes(self):
        """Remove the debug objects that the events returned from their last drawing."""
        for node in self._nodes:
            self._env.scene.clear_debug_object(node)
        self._nodes = []
