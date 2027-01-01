"""
The pose a spec's ActuatorManagers reset the robot to.

The frontend works the pose out by the same rules, in ``robot/pose.ts``. Change both together.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from genesis_forge.spec.refs import tag_of

# The pattern that matches every joint
ALL_JOINTS = ".*"


def default_pose(spec: dict, joints: list[str]) -> dict[str, float]:
    """
    The position of each joint in the spec's default_pos. A joint that no ActuatorManager sets is
    at 0.

    Args:
        spec: The whole spec.
        joints: The names of the robot's movable joints.
    """
    pose = dict.fromkeys(joints, 0.0)
    for manager in spec.get("managers", []):
        args = manager.get("args", {})
        default_pos = args.get("default_pos")
        is_actuator_manager = manager.get("class") == "ActuatorManager"
        if not is_actuator_manager or default_pos is None:
            continue
        joint_patterns = args.get("joint_names", ALL_JOINTS)
        if isinstance(joint_patterns, str):
            joint_patterns = [joint_patterns]
        # A tagged dict, like {"$obj": "NoisyValue", ...}, is one value for every joint. Any
        # other dict holds a value for each pattern.
        is_one_value = (
            not isinstance(default_pos, dict) or tag_of(default_pos) is not None
        )
        positions = {ALL_JOINTS: default_pos} if is_one_value else default_pos
        for joint in joints:
            is_managed = _first_match(joint_patterns, joint) is not None
            pattern = _first_match(positions, joint)
            if is_managed and pattern is not None:
                pose[joint] = _number(positions[pattern])
    return pose


def _first_match(patterns: Iterable[str], joint: str) -> str | None:
    """The first pattern that is the joint's name, or matches all of it as a regex."""
    for pattern in patterns:
        is_match = pattern == joint or re.fullmatch(pattern, joint) is not None
        if is_match:
            return pattern
    return None


def _number(position: Any) -> float:
    """
    A default_pos value as a number: a plain number, or the value a NoisyValue adds noise to. Any
    other value counts as 0.
    """
    tag = tag_of(position)
    if tag == "$obj":
        args = position.get("args") or {}
        position = args.get("value")
    # Python counts True and False as ints, but the frontend doesn't count them as numbers
    is_number = isinstance(position, (int, float)) and not isinstance(position, bool)
    return float(position) if is_number else 0.0
