"""Answers questions about a parameter's type, like what a ``$ref`` in it may point to."""

from __future__ import annotations

import logging
import re
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Union, get_args, get_origin

import torch

from genesis_forge.genesis_env import GenesisEnv

logger = logging.getLogger(__name__)

# The category of an MDP function, and of the function a config item takes. For most items, the
# two are the same. The event items differ:
#   - "startup" and "reset" items take an "event" function
#   - "event" items run on an interval, and take an "event" or a "duration_event" function
# A "condition" is a function that decides when a curriculum item runs.
FunctionCategory = Literal[
    "reward",
    "termination",
    "observation",
    "startup",
    "reset",
    "event",
    "duration_event",
    "curriculum",
    "condition",
    "any",
]

# The config item TypedDicts, and the category of function each one's "fn" takes
CONFIG_FN_CATEGORIES: dict[str, FunctionCategory] = {
    "RewardConfig": "reward",
    "TerminationConfig": "termination",
    "ObservationConfig": "observation",
    "StartupEventConfig": "startup",
    "ResetEventConfig": "reset",
    "IntervalEventConfig": "event",
    # For the deprecated EntityManager, so specs that still use it can be edited
    "EntityResetConfig": "reset",
    "MonitorConfig": "any",
    "CurriculumConfig": "curriculum",
}

# What ref_kinds calls a method of an MDP function, like terrain_level's subterrain
METHOD_KIND = "method"

# What ref_kinds calls a function of the environment that's true or false for each one, like
# what the velocity command's when_stopped returns
CONDITION_KIND = "condition"

# Types that are written as plain JSON, so a $ref can't point to one
_PLAIN_TYPES = (int, float, bool, str, bytes, type(None), dict, list, tuple, set)

# Names in an unresolved hint that aren't classes a $ref could point to
_TYPING_NAMES = frozenset(
    {"None", "Any", "Literal", "Callable", "Mapping", "Sequence", "ClassVar"}
)

# A capitalized name in a hint's source, with any modules before it, like "gs.RigidEntity"
_CLASS_NAME = re.compile(r"[\w.]*[A-Z]\w*")


@dataclass(frozen=True)
class UnresolvedHint:
    """A hint that couldn't be evaluated, kept as its source text for its class names."""

    source: str

    @property
    def class_names(self) -> frozenset[str]:
        """The names of the classes in the hint, without their modules."""
        paths = _CLASS_NAME.findall(self.source)
        names = {path.rsplit(".", 1)[-1] for path in paths}
        return frozenset(names - _TYPING_NAMES)


def union_args(annotation: Any) -> tuple[Any, ...] | None:
    """The types in a union like ``int | None``, or None for any other type."""
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        return get_args(annotation)
    return None


def is_typeddict(annotation: Any) -> bool:
    return (
        isinstance(annotation, type)
        and issubclass(annotation, dict)
        and hasattr(annotation, "__required_keys__")
    )


def is_mapping_type(origin: Any) -> bool:
    """Whether a type's origin, from ``get_origin``, is a dict or another kind of mapping."""
    return isinstance(origin, type) and issubclass(origin, Mapping)


def is_no_argument_callable(annotation: Any) -> bool:
    """
    Whether a type is a callable without arguments, like ``Callable[[], str]``. An MDP function
    takes the environment, so it can't be one. A method of an MDP function can.
    """
    args = get_args(annotation)
    return get_origin(annotation) is Callable and bool(args) and args[0] == []


def is_env_condition(annotation: Any) -> bool:
    """
    Whether a type is ``Callable[[GenesisEnv], torch.Tensor]``, like a reward's ``when``. A
    curriculum's ``when`` isn't, because it has one answer for all the environments.
    """
    is_callable = get_origin(annotation) is Callable
    return is_callable and get_args(annotation) == ([GenesisEnv], torch.Tensor)


def takes_int_keys(annotation: Any) -> bool:
    """Whether a parameter of this type takes a dict with whole numbers as its keys."""
    for member in _union_members(annotation):
        args = get_args(member)
        is_mapping = is_mapping_type(get_origin(member))
        if is_mapping and args and args[0] is int:
            return True
    return False


def _union_members(annotation: Any) -> tuple[Any, ...]:
    """The types in a union, or the type itself when it isn't a union."""
    args = union_args(annotation)
    return args if args is not None else (annotation,)


def ref_kinds(annotation: Any) -> frozenset[str]:
    """
    The class names a ``$ref`` may point to, for an argument of this type.

    Classes that are plain JSON values are left out, so ``RigidEntity | list[RigidEntity] |
    None`` gives ``{"RigidEntity"}``. An empty result means a ``$ref`` may point to anything,
    as with ``Any``.
    """
    if isinstance(annotation, UnresolvedHint):
        return annotation.class_names
    # Any is a class to Python, but it isn't the class of anything
    if annotation is Any:
        return frozenset()
    is_method = is_no_argument_callable(annotation)
    if is_method:
        return frozenset({METHOD_KIND})
    is_condition = is_env_condition(annotation)
    if is_condition:
        return frozenset({CONDITION_KIND})
    members = union_args(annotation)
    origin = get_origin(annotation)
    if members is None and origin is not None and origin is not Literal:
        members = get_args(annotation)
    if members is not None:
        return frozenset().union(*(ref_kinds(member) for member in members))

    # A TypedDict is a dict, so it counts as plain JSON too
    if not isinstance(annotation, type) or issubclass(annotation, _PLAIN_TYPES):
        return frozenset()
    return frozenset({annotation.__name__})


def takes_function_config(annotation: Any) -> bool:
    """Whether this type only takes config items with a function, like a RewardConfig."""
    members = [
        member for member in _union_members(annotation) if member is not type(None)
    ]
    return bool(members) and all(
        is_typeddict(member) and member.__name__ in CONFIG_FN_CATEGORIES
        for member in members
    )


def takes_list(annotation: Any) -> bool:
    """Whether a parameter of this type takes a list, like ``RigidEntity | list[RigidEntity]``."""
    return any(
        get_origin(member) in (list, tuple, Sequence) or member in (list, tuple)
        for member in _union_members(annotation)
    )


def wants_tuple(annotation: Any) -> bool:
    """Whether a parameter of this type takes a tuple, and doesn't take a list."""
    members = _union_members(annotation)
    has_tuple = any(
        get_origin(member) is tuple or member is tuple for member in members
    )
    has_list = any(
        get_origin(member) in (list, Sequence) or member is list for member in members
    )
    return has_tuple and not has_list


def wants_float(annotation: Any) -> bool:
    """Whether a parameter of this type takes a float, and doesn't take an int."""
    members = _union_members(annotation)
    return float in members and int not in members


def takes_only_whole_numbers(annotation: Any) -> bool:
    """Whether a parameter of this type takes an int or a pair of ints, and never a float."""
    members = _union_members(annotation)
    takes_int = int in members or tuple[int, int] in members
    takes_float = float in members or tuple[float, float] in members
    return takes_int and not takes_float


def item_hints(annotation: Any) -> Callable[[str], Any]:
    """
    The types of the values in a dict of type ``annotation``, as a function that takes a key
    and returns the type of its value. The function returns None when the type isn't known.
    """
    for member in _union_members(annotation):
        is_config = is_typeddict(member)
        if is_config:
            return _typeddict_item_hints(member)
        is_mapping = is_mapping_type(get_origin(member))
        if is_mapping:
            args = get_args(member)
            value_hint = args[1] if args else None
            return lambda key: value_hint
    return lambda key: None


def _typeddict_item_hints(config_class: type) -> Callable[[str], Any]:
    try:
        hints = typing.get_type_hints(config_class)
    except (NameError, TypeError, SyntaxError) as error:
        logger.warning(
            "couldn't read the types in %s: %s", config_class.__name__, error
        )
        hints = {}
    return lambda key: _strip_required(hints.get(key))


def sequence_item_hint(annotation: Any) -> Callable[[int], Any]:
    """
    The types of the items in a list of type ``annotation``, as a function that takes an index
    and returns the type of that item. The function returns None when the type isn't known.
    """
    for member in _union_members(annotation):
        origin = get_origin(member)
        args = get_args(member)
        if not args:
            continue
        # tuple[int, ...] has the same type for every item, like a list
        is_uniform_tuple = origin is tuple and len(args) == 2 and args[1] is Ellipsis
        if is_uniform_tuple or origin in (list, Sequence, set, frozenset):
            return lambda index: args[0]
        if origin is tuple:
            return lambda index: args[index] if index < len(args) else None
    return lambda index: None


def _strip_required(hint: Any) -> Any:
    """The type inside a TypedDict key's ``NotRequired[...]`` or ``Required[...]``."""
    origin = get_origin(hint)
    if origin in (typing.NotRequired, typing.Required):
        return get_args(hint)[0]
    return hint
