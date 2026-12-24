"""
Curriculum functions, for the `CurriculumManager`. These are the functions it executes as
training progresses, and the conditions that decide when.

A curriculum changes the settings the other managers already use, like a reward's
weight, a param of an MDP function, or a command range. The managers read these settings
on every step, so a change takes effect on the next one. Changing a param of an MDP
function rebuilds the function, the same as changing it anywhere else.

Pass ``iterations`` to set the value at fixed training iterations (see
`GenesisEnv.iteration`). Each value holds until the next one, and before the first one,
the value stays as you configured it. Or pass ``increment``, and an optional ``limit``, to
add to the value each time the item runs.
"""

from .conditions import RewardConditionMdpFn, reward_at_least, reward_below
from .terrain import terrain_level
from .value import ValueCurriculumMdpFn, command_range, fn_param, reward_weight

__all__ = [
    "RewardConditionMdpFn",
    "ValueCurriculumMdpFn",
    "command_range",
    "fn_param",
    "reward_at_least",
    "reward_below",
    "reward_weight",
    "terrain_level",
]
