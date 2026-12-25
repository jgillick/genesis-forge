"""
MDP function libraries for rewards, terminations, observations, events, and resets.

All functions follow the signature ``(env: GenesisEnv, **params) -> torch.Tensor``
and return batched tensors of shape ``(num_envs,)`` (scalar per env) or
``(num_envs, N)`` (vector per env for observations).

Submodules:
- `rewards` — reward functions (e.g. ``base_height``, ``command_tracking_lin_vel``)
- `terminations` — termination conditions (e.g. ``bad_orientation``, ``timeout``)
- `observations` — observation functions (e.g. ``entity_linear_velocity``)
- `events` — events during an episode (e.g. ``push_force``)
- `reset` — reset events that set an entity's starting state (e.g. ``position``)
- `randomize` — domain randomization events (e.g. ``friction``)
- `curriculum` — changes for the `CurriculumManager` (e.g. ``reward_weight``) and its conditions
"""

from . import curriculum, events, observations, randomize, reset, rewards, terminations

__all__ = [
    "curriculum",
    "events",
    "observations",
    "randomize",
    "reset",
    "rewards",
    "terminations",
]
