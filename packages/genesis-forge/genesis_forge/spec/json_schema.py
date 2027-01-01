"""Describes Python types as JSON Schema, for the studio's forms."""

from __future__ import annotations

import enum
import logging
import typing
from collections.abc import Callable, Sequence
from typing import Any, Literal, get_args, get_origin

from genesis_forge.managers.actuator.noisy_value import NoisyValue
from genesis_forge.managers.config.mdp_fn import (
    CurriculumMdpFn,
    DurationEventMdpFn,
    EventMdpFn,
    MdpFn,
)
from genesis_forge.managers.monitor import MotorSpec
from genesis_forge.mdp.curriculum import RewardConditionMdpFn

from .docstrings import is_deprecated, key_docs
from .type_hints import (
    CONDITION_KIND,
    CONFIG_FN_CATEGORIES,
    METHOD_KIND,
    FunctionCategory,
    UnresolvedHint,
    is_mapping_type,
    is_no_argument_callable,
    is_typeddict,
    ref_kinds,
    union_args,
)

logger = logging.getLogger(__name__)

# Plain classes a manager argument can be. A spec writes them as {"$obj": name, "args": {...}}.
VALUE_CLASSES: dict[str, type] = {"NoisyValue": NoisyValue, "MotorSpec": MotorSpec}

# The JSON type of each Python class that JSON can hold
JSON_TYPES: dict[type, str] = {
    type(None): "null",
    bool: "boolean",
    int: "integer",
    float: "number",
    str: "string",
    list: "array",
    tuple: "array",
    set: "array",
    dict: "object",
}


# A parameter that takes one of the MDP functions the managers use, like fn_param's target. A
# new function wouldn't be in any manager, so this is a $ref.
FUNCTION_REF_SCHEMA = {"x-ref": ["MdpFn"]}


def function_category(cls: type, default: FunctionCategory | None) -> FunctionCategory:
    """The category of an MDP function: from its base class if that says, or ``default``."""
    # DurationEventMdpFn comes first because it's an EventMdpFn too
    base_categories = {
        CurriculumMdpFn: "curriculum",
        RewardConditionMdpFn: "condition",
        DurationEventMdpFn: "duration_event",
        EventMdpFn: "event",
    }
    for base, category in base_categories.items():
        is_category = issubclass(cls, base)
        if is_category:
            return category
    return default or "any"


def type_schema(
    annotation: Any, namespace: dict[str, Any], _seen: frozenset = frozenset()
) -> dict[str, Any]:
    """
    A JSON Schema fragment for a Python type.

    Values JSON can't hold are marked with ``x-`` keys the studio understands: ``x-ref`` (class
    names a $ref may point to), ``x-fn`` (an MDP function of a category), ``x-obj`` (a value
    class) and ``x-tensor``.

    Args:
        annotation: The type.
        namespace: Extra names to resolve a TypedDict's hints with.
        _seen: The TypedDicts this type is inside of. A TypedDict that contains itself is
               described only once.
    """
    if isinstance(annotation, UnresolvedHint):
        class_names = annotation.class_names
        return {"x-ref": sorted(class_names)} if class_names else {}
    if annotation is None or annotation is Any:
        return {}

    members = union_args(annotation)
    if members is not None:
        options = [type_schema(member, namespace, _seen) for member in members]
        # A parameter like `Callable | MdpFn` takes a new function, not a $ref to one
        takes_new_function = any("x-fn" in option for option in options)
        if takes_new_function:
            options = [option for option in options if option != FUNCTION_REF_SCHEMA]
        # An empty schema allows anything, so the whole union does too
        allows_anything = {} in options
        return {} if allows_anything else {"anyOf": options}

    is_method = is_no_argument_callable(annotation)
    if is_method:
        return {"x-ref": [METHOD_KIND]}
    origin = get_origin(annotation)
    if origin is not None:
        return _generic_schema(origin, get_args(annotation), namespace, _seen)
    is_config = is_typeddict(annotation)
    if is_config:
        return _typeddict_schema(annotation, namespace, _seen)
    return _class_schema(annotation) if isinstance(annotation, type) else {}


def _generic_schema(
    origin: Any, args: tuple[Any, ...], namespace: dict[str, Any], _seen: frozenset
) -> dict[str, Any]:
    """
    The schema of a type with arguments, like ``list[int]``, for :func:`type_schema`.
    ``origin`` is the type without them, like ``list``.
    """
    if origin is Literal:
        return {"enum": list(args)}
    if origin is typing.Annotated:
        return type_schema(args[0], namespace, _seen)
    if origin is tuple:
        # tuple[int, ...] has any number of items, all of the same type
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": type_schema(args[0], namespace, _seen)}
        return {
            "type": "array",
            "prefixItems": [type_schema(arg, namespace, _seen) for arg in args],
            "minItems": len(args),
            "maxItems": len(args),
        }
    is_sequence = isinstance(origin, type) and issubclass(origin, Sequence)
    if is_sequence or origin in (set, frozenset):
        item_schema = type_schema(args[0], namespace, _seen) if args else {}
        return {"type": "array", "items": item_schema}
    is_mapping = is_mapping_type(origin)
    if is_mapping:
        value_schema = type_schema(args[1], namespace, _seen) if args else {}
        # The only keys are known, like the "x", "y" and "z" of a reset's rotation
        has_known_keys = bool(args) and get_origin(args[0]) is Literal
        if has_known_keys:
            names = get_args(args[0])
            return {"type": "object", "properties": dict.fromkeys(names, value_schema)}
        schema = {"type": "object", "additionalProperties": value_schema}
        # JSON's keys are always strings, so a whole number is a string of digits
        if args and args[0] is int:
            schema["propertyNames"] = {"pattern": r"^\d+$"}
        return schema
    return {"x-fn": "any"} if origin is Callable else {}


def _class_schema(cls: type) -> dict[str, Any]:
    """The schema of a class, like ``int`` or ``RigidEntity``, for :func:`type_schema`."""
    if cls in JSON_TYPES:
        return {"type": JSON_TYPES[cls]}
    if cls is MdpFn:
        return dict(FUNCTION_REF_SCHEMA)
    if issubclass(cls, MdpFn):
        return {"x-fn": function_category(cls, "any")}
    # The managers' configs use protocols for the functions they take
    is_protocol = getattr(cls, "_is_protocol", False)
    if is_protocol:
        return {"x-fn": "any"}
    if cls.__name__ in VALUE_CLASSES:
        return {"x-obj": cls.__name__}
    if issubclass(cls, enum.Enum):
        # A spec has the name of the member, like "Newton" for Genesis's constraint_solver
        return {"enum": [member.name for member in cls]}
    if cls.__name__ == "Tensor":
        return {"x-tensor": True}
    return {"x-ref": sorted(ref_kinds(cls))}


def _typeddict_schema(
    config_class: type, namespace: dict[str, Any], _seen: frozenset
) -> dict[str, Any]:
    """The schema of a TypedDict, like a RewardConfig, for :func:`type_schema`."""
    if config_class in _seen:
        return {"type": "object"}
    try:
        hints = typing.get_type_hints(
            config_class, localns=namespace, include_extras=True
        )
    except (NameError, TypeError, SyntaxError) as error:
        logger.warning(
            "couldn't read the types in %s: %s", config_class.__name__, error
        )
        hints = {}

    # Python's own __required_keys__ is wrong when the hints are strings, because it doesn't
    # see the NotRequired inside them. The resolved hints have it.
    required = []
    properties = {}
    for name, hint in hints.items():
        marker = get_origin(hint)
        value_type = hint
        is_required = config_class.__total__
        if marker in (typing.NotRequired, typing.Required):
            value_type = get_args(hint)[0]
            is_required = marker is typing.Required
        if is_required:
            required.append(name)
        properties[name] = type_schema(value_type, namespace, _seen | {config_class})

    for name, doc in key_docs(config_class).items():
        is_marked_deprecated = is_deprecated(doc)
        if is_marked_deprecated and name in properties:
            properties[name] = {**properties[name], "deprecated": True}

    category = CONFIG_FN_CATEGORIES.get(config_class.__name__)
    if category and "fn" in properties:
        properties["fn"] = {"x-fn": category}
    if category and "when" in properties:
        takes_manager_condition = CONDITION_KIND in ref_kinds(hints["when"])
        properties["when"] = (
            {"anyOf": [{"x-ref": [CONDITION_KIND]}, {"x-fn": "any"}]}
            if takes_manager_condition
            else {"x-fn": "condition"}
        )
    return {
        "type": "object",
        "title": config_class.__name__,
        "properties": properties,
        "required": sorted(required),
    }
