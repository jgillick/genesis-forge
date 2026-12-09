from typing import NotRequired, TypedDict


class ContactDebugVisualizerConfig(TypedDict):
    """Defines the configuration for the contact debug visualizer."""

    color: NotRequired[tuple[float, float, float, float]]
    """The color of the contact ball"""

    radius: NotRequired[float]
    """The radius of the visualization sphere"""

    force_threshold: NotRequired[float]
    """The threshold, in Newtons, for the contact force to be visualized"""

    ##
    # DEPRECATED
    #
    envs_idx: NotRequired[list[int] | None]
    """Deprecated: the contacts are drawn in every rendered environment"""

    fps: NotRequired[int]
    """Deprecated: the contacts are drawn on every step"""


DEFAULT_VISUALIZER_CONFIG: ContactDebugVisualizerConfig = {
    "size": 0.03,
    "color": (0.5, 0.0, 0.0, 1.0),
    "force_threshold": 1.0,
}
