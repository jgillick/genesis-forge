"""
Checks a spec, and turns its manager arguments into Python objects.

Arguments are written as JSON with a few tagged values (see :mod:`genesis_forge.spec.schema`).
:func:`validate` checks them against the :class:`~genesis_forge.spec.registry.Registry` without
building anything, so the studio can report every mistake at once. :class:`Resolver` decodes
the arguments inside ``config()``, when the scene objects they refer to exist.
"""

from __future__ import annotations

import importlib
import logging
import re
import typing
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import Any, get_args, get_origin

import genesis as gs
import torch

from .registry import (
    CONFIG_FN_CATEGORIES,
    GENESIS_OPTIONS,
    ManagerInfo,
    ParamInfo,
    Registry,
    is_mapping_type,
    is_typeddict,
    option_enum,
    ref_kinds,
    union_args,
)
from .schema import SensorSpec, Spec, SpecError, split_type

logger = logging.getLogger(__name__)

TAGS = ("$ref", "$fn", "$obj", "$tensor", "$code")

# "my_pkg.module:name" or "my_pkg.module.name"
CODE_PATH = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*[:.][A-Za-z_]\w*")

# ManagedEnvironment.add_manager allows only one manager of each of these types
SINGLETON_MANAGER_TYPES = ("reward", "termination")

# The categories of the MDP functions an EventManager runs. Only these functions can take a
# group of objects as their entity, and run once for each object.
EVENT_CATEGORIES = ("startup", "reset", "event", "duration_event")

# The EventManager arguments that hold events. "cfg" is the deprecated name for "on_interval".
EVENT_MODES = ("on_startup", "on_reset", "on_interval", "cfg")

# The EventManager arguments whose events run once, so a duration event can't be in them
INSTANT_EVENT_MODES = ("on_startup", "on_reset")


def tag_of(value: Any) -> str | None:
    """The tag of a tagged value, or None for plain JSON."""
    if isinstance(value, dict):
        for tag in TAGS:
            if tag in value:
                return tag
    return None


def split_code_path(path: str) -> tuple[str, str]:
    """A ``$code`` path's module and name, from ``"module:name"`` or ``"module.name"``."""
    module, colon, name = path.partition(":")
    if not colon:
        module, _, name = path.rpartition(".")
    return module, name


def iter_refs(value: Any) -> Iterator[str]:
    """Every ``$ref`` target inside a JSON value."""
    if isinstance(value, dict):
        if "$ref" in value:
            yield value["$ref"]
            return
        for item in value.values():
            yield from iter_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_refs(item)


def manager_order(spec: Spec) -> list[str]:
    """
    The manager ids, in the order to construct the managers. Each manager comes after the
    managers it refers to. Otherwise, they keep the spec's order.

    Raises:
        SpecError: If managers refer to each other in a cycle.
    """
    ids = [manager.id for manager in spec.managers]
    dependencies: dict[str, set[str]] = {}
    for manager in spec.managers:
        targets = iter_refs(manager.args)
        dependencies[manager.id] = {
            target for target in targets if target in ids and target != manager.id
        }

    order: list[str] = []
    while len(order) < len(ids):
        waiting = [manager_id for manager_id in ids if manager_id not in order]
        ready = [
            manager_id
            for manager_id in waiting
            if dependencies[manager_id] <= set(order)
        ]
        if not ready:
            raise SpecError(
                f"these managers refer to each other in a cycle: {sorted(waiting)}",
                "managers",
            )
        order.append(ready[0])
    return order


def scene_ref_kinds(spec: Spec) -> dict[str, frozenset[str]]:
    """The class names of each scene object a ``$ref`` can point to, by its ``$ref`` name."""
    kinds = {"robot": frozenset({"RigidEntity"}), "terrain": frozenset({"RigidEntity"})}
    if spec.scene.terrain.type == "layout":
        kinds["terrain_layout"] = frozenset({"TerrainLayout"})
    for name, sensor in spec.scene.sensors.items():
        kinds[f"sensors.{name}"] = frozenset({sensor.kind})
    for name in spec.scene.objects:
        kinds[f"objects.{name}"] = frozenset({"RigidEntity"})
    return kinds


def object_groups(spec: Spec) -> dict[str, int]:
    """How many objects each group has, by its ``$ref`` name, ``objects.<name>``."""
    return {f"objects.{name}": obj.count for name, obj in spec.scene.objects.items()}


def fanned_out(item: Any, groups: Mapping[str, int]) -> str | None:
    """
    The ``$ref`` name of the object group an event has to run for, once per object. None if
    the event runs only once.

    An event runs once per object when its function's ``entity`` is a ``$ref`` to a group of
    more than one object. The copies are named ``<event>_<i>``.

    Args:
        item: The event's config item.
        groups: How many objects each group has, from :func:`object_groups`.
    """
    fn = item.get("fn") if isinstance(item, dict) else None
    fn_tag = tag_of(fn)
    if fn_tag != "$fn":
        return None

    args = fn.get("args")
    entity = args.get("entity") if isinstance(args, dict) else None
    entity_tag = tag_of(entity)
    if entity_tag != "$ref":
        return None

    target = entity["$ref"]
    if not isinstance(target, str):
        return None
    object_count = groups.get(target, 1)
    return target if object_count > 1 else None


def takes_list(annotation: Any) -> bool:
    """Whether a parameter of this type takes a list, like ``RigidEntity | list[RigidEntity]``."""
    return any(
        get_origin(member) in (list, tuple, Sequence) or member in (list, tuple)
        for member in _union_members(annotation)
    )


"""
Validation
"""


def validate(spec: Spec, registry: Registry | None = None) -> list[SpecError]:
    """
    Check a spec without building it.

    Returns every problem found, so they can all be shown together. An empty list means the
    spec should build. Some problems only show when Genesis builds the scene, like a sensor on
    a link the robot doesn't have.
    """
    registry = registry or Registry(spec.imports)
    checker = _Checker(spec, registry)
    checker.check()
    return checker.errors


def require_valid(spec: Spec, registry: Registry) -> None:
    """Raise a :class:`SpecError` listing every problem in the spec, if it has any."""
    errors = validate(spec, registry)
    if errors:
        problems = "\n".join(f"  - {error}" for error in errors)
        raise SpecError(f"the spec has problems:\n{problems}")


class _Checker:
    """Collects a spec's problems in ``errors``, for :func:`validate`."""

    def __init__(self, spec: Spec, registry: Registry):
        self.spec = spec
        self.registry = registry
        self.errors: list[SpecError] = []
        #: The class names of everything a $ref can point to, by its $ref name
        self.targets: dict[str, frozenset[str]] = scene_ref_kinds(spec)
        #: How many objects each group has, by its $ref name
        self.groups = object_groups(spec)
        for manager in spec.managers:
            try:
                manager_class = registry.manager(manager.cls).cls
            except SpecError:
                # check_managers reports the unknown class. With no class names here, a $ref
                # to this manager isn't reported as well.
                self.targets[manager.id] = frozenset()
                continue
            self.targets[manager.id] = frozenset(
                base.__name__ for base in manager_class.__mro__
            )

    def error(self, message: str, where: str) -> None:
        self.errors.append(SpecError(message, where))

    def check(self) -> None:
        try:
            manager_order(self.spec)
        except SpecError as error:
            self.errors.append(error)

        self.check_scene()
        self.check_managers()

    def check_managers(self) -> None:
        # The id of the last manager found of each singleton type
        singleton_ids: dict[str, str] = {}
        for i, manager in enumerate(self.spec.managers):
            where = f"managers[{i}] ({manager.id})"
            try:
                info = self.registry.manager(manager.cls)
            except SpecError as error:
                self.error(str(error), where)
                continue
            if info.type in SINGLETON_MANAGER_TYPES:
                if info.type in singleton_ids:
                    self.error(
                        f"only one {info.type} manager is allowed, "
                        f"'{singleton_ids[info.type]}' is already one",
                        where,
                    )
                singleton_ids[info.type] = manager.id
            targets = list(iter_refs(manager.args))
            if manager.id in targets:
                self.error("a manager can't refer to itself", where)
            self.check_args(manager.args, info.params, info.accepts_extra, where)
            if info.type == "event":
                for mode in EVENT_MODES:
                    self.check_events(manager.args.get(mode), mode, f"{where}.{mode}")

    def check_scene(self) -> None:
        scene = self.spec.scene
        # RobotSpec has its own fields for these, so they can't be in its options too
        robot_fields = {"file", "pos", "quat"}
        morph = self.registry.morphs[scene.robot.morph].cls
        self.check_options(
            scene.robot.options, morph, robot_fields, "scene.robot.options"
        )
        for key, (_, left_out) in GENESIS_OPTIONS.items():
            options_class = self.registry.options[key].cls
            self.check_options(
                getattr(scene, key), options_class, left_out, f"scene.{key}"
            )
        for name, sensor in scene.sensors.items():
            self.check_sensor(sensor, f"scene.sensors.{name}")
        self.check_terrain()

    def check_terrain(self) -> None:
        terrain = self.spec.scene.terrain
        option_params = dict(self.registry.terrain_layout.params)
        # The environment passes the scene, and the spec has its own field for the grid
        del option_params["scene"], option_params["grid"]
        self.check_args(terrain.options, option_params, False, "scene.terrain.options")
        for x, row in enumerate(terrain.grid):
            for y, cell in enumerate(row):
                where = f"scene.terrain.grid[{x}][{y}]"
                self.check_typed(cell, self.registry.subterrains, "subterrain", where)

    def check_sensor(self, sensor: SensorSpec, where: str) -> None:
        info = self.registry.sensors.get(sensor.type)
        if info is None:
            self.error(
                f"unknown sensor type '{sensor.type}', expected one of "
                f"{sorted(self.registry.sensors)}",
                where,
            )
            return
        options = dict(sensor.options)
        has_pattern = "pattern" in options
        pattern = options.pop("pattern", None)
        # The spec sets the sensor's placement with its link, site and offset fields
        placement = {"entity_idx", "link_idx_local", "pos_offset", "euler_offset"}
        self.check_options(options, info.cls, placement, f"{where}.options")

        if not info.patterns:
            if has_pattern:
                self.error(f"a {sensor.type} takes no pattern", f"{where}.options")
            return
        if not has_pattern:
            needs_pattern = info.cls.model_fields["pattern"].is_required()
            if needs_pattern:
                self.error("'pattern' is required", f"{where}.options")
            return
        patterns = {name: self.registry.patterns[name] for name in info.patterns}
        self.check_typed(pattern, patterns, "pattern", f"{where}.options.pattern")

    def check_typed(
        self, value: Any, kinds: Mapping[str, ManagerInfo], noun: str, where: str
    ) -> None:
        """
        Check a value like ``{"type": "<class>", ...its arguments}``.

        Args:
            value: The value.
            kinds: The classes it can be, by name.
            noun: What to call the value in an error, like "pattern".
            where: Where the value is in the spec.
        """
        class_name = value.get("type") if isinstance(value, dict) else None
        if not isinstance(class_name, str) or class_name not in kinds:
            self.error(
                f"unknown {noun} {class_name!r}, expected one of {sorted(kinds)}",
                where,
            )
            return
        _, args = split_type(value)
        info = kinds[class_name]
        self.check_args(args, info.params, info.accepts_extra, where)

    def check_options(
        self,
        options: dict[str, Any],
        cls: type,
        left_out: Collection[str],
        where: str,
    ) -> None:
        """
        Check the options for ``cls``, one of Genesis's option classes. Each name has to be one
        of its fields, besides ``left_out``. An enum's value has to be the name of a member.
        """
        known = set(cls.model_fields).difference(left_out)
        for name, value in options.items():
            if name not in known:
                self.error(
                    f"unknown option '{name}', expected one of {sorted(known)}", where
                )
                continue
            enum_cls = option_enum(cls, name)
            if enum_cls is None or value is None:
                continue
            members = [member.name for member in enum_cls]
            if value not in members:
                self.error(
                    f"expected one of {members}, got {value!r}", f"{where}.{name}"
                )

    def check_args(
        self,
        args: dict[str, Any],
        params: dict[str, ParamInfo],
        accepts_extra: bool,
        where: str,
        group_param: str | None = None,
    ) -> None:
        """
        Check the arguments for a function or class.

        Args:
            args: The arguments, by name.
            params: The parameters of the function or class.
            accepts_extra: Whether it also takes arguments that aren't in ``params``.
            where: Where the arguments are in the spec.
            group_param: The parameter that can be a group of objects, if there is one. The
                         function then runs once for each object.
        """
        if not isinstance(args, dict):
            self.error(f"'args' must be an object, got {args!r}", where)
            return
        # Exported code passes the arguments by keyword, so each name has to be valid Python
        for name in args:
            is_identifier = name.isidentifier()
            if not is_identifier:
                self.error(f"'{name}' can't be an argument's name", where)
        if not accepts_extra:
            for name in sorted(set(args) - set(params)):
                self.error(
                    f"unknown argument '{name}', expected one of {sorted(params)}",
                    where,
                )
        for name, param in params.items():
            if name in args:
                self.check_value(
                    args[name], param.annotation, f"{where}.{name}", name == group_param
                )
            elif param.required:
                self.error(f"'{name}' is required", where)

    def check_value(
        self, value: Any, annotation: Any, where: str, can_be_group: bool = False
    ) -> None:
        """
        Check a value against the type of the parameter it's for.

        ``can_be_group`` is whether a ``$ref`` to a group of objects is allowed even when the
        parameter takes one object.
        """
        tag = tag_of(value)
        if tag in ("$ref", "$fn", "$obj") and not isinstance(value[tag], str):
            self.error(f"'{tag}' must be a name, got {value[tag]!r}", where)
        elif tag == "$ref":
            self.check_ref(value["$ref"], annotation, where, can_be_group)
        elif tag == "$fn":
            try:
                info = self.registry.function(value["$fn"])
            except SpecError as error:
                self.error(str(error), where)
                return
            self.check_args(
                value.get("args") or {},
                info.params,
                False,
                f"{where}.args",
                group_param="entity" if info.category in EVENT_CATEGORIES else None,
            )
        elif tag == "$obj":
            try:
                info = self.registry.value(value["$obj"])
            except SpecError as error:
                self.error(str(error), where)
                return
            self.check_args(
                value.get("args") or {}, info.params, False, f"{where}.args"
            )
        elif tag == "$tensor":
            is_numbers = self._is_numbers(value["$tensor"])
            if not is_numbers:
                self.error(
                    "'$tensor' must be a number or a (nested) list of numbers", where
                )
        elif tag == "$code":
            path = value["$code"]
            is_code_path = isinstance(path, str) and CODE_PATH.fullmatch(path)
            if not is_code_path:
                self.error(
                    f"'$code' must be an import path like 'my_pkg.module:name', got {path!r}",
                    where,
                )
        elif isinstance(value, dict):
            needs_function = takes_function_config(annotation)
            if needs_function and "fn" not in value:
                self.error("'fn' is required", where)
            hint_for = item_hints(annotation)
            for key, item in value.items():
                self.check_value(item, hint_for(key), f"{where}.{key}")
        elif isinstance(value, list):
            hint_at = sequence_item_hint(annotation)
            for i, item in enumerate(value):
                self.check_value(item, hint_at(i), f"{where}[{i}]")

    def check_ref(
        self, target: Any, annotation: Any, where: str, can_be_group: bool = False
    ) -> None:
        """Check that a ``$ref`` points to something in the spec that the parameter takes."""
        if target not in self.targets:
            self.error(f"'$ref' to '{target}', which isn't in the spec", where)
            return
        allowed_kinds = ref_kinds(annotation)
        target_kinds = self.targets[target]
        # Either set is empty when the classes aren't known, and then anything is allowed
        if allowed_kinds and target_kinds and not (allowed_kinds & target_kinds):
            expected = " or ".join(sorted(allowed_kinds))
            self.error(f"'{target}' can't be used here: expected {expected}", where)

        object_count = self.groups.get(target, 1)
        takes_one = annotation is not None and not takes_list(annotation)
        if object_count > 1 and takes_one and not can_be_group:
            self.error(
                f"'{target}' is {object_count} objects, and this takes one. Only an event's "
                "entity can be a group, which runs the event once for each object.",
                where,
            )

    def check_events(self, cfg: Any, mode: str, where: str) -> None:
        """
        Check which events have a duration. A duration event needs a ``duration_range_s``, and
        other events can't have one. Duration events only run on an interval, so they can't be
        in ``on_startup`` or ``on_reset``.
        """
        if not isinstance(cfg, dict):
            return
        for name, item in cfg.items():
            fn = item.get("fn") if isinstance(item, dict) else None
            fn_tag = tag_of(fn)
            fn_name = fn["$fn"] if fn_tag == "$fn" else None
            # check_value reports a function that isn't in the registry
            if not isinstance(fn_name, str) or fn_name not in self.registry.functions:
                continue
            is_duration_event = (
                self.registry.functions[fn_name].category == "duration_event"
            )
            has_duration = "duration_range_s" in item
            if is_duration_event and mode in INSTANT_EVENT_MODES:
                self.error(
                    f"'{fn_name}' is a duration event, which only runs on an interval: "
                    "move it to 'on_interval'",
                    f"{where}.{name}",
                )
            elif is_duration_event and not has_duration:
                self.error(
                    f"'{fn_name}' is a duration event, so it needs a 'duration_range_s'",
                    f"{where}.{name}",
                )
            elif has_duration and not is_duration_event:
                self.error(
                    f"'duration_range_s' is only for duration events, and '{fn_name}' isn't one",
                    f"{where}.{name}",
                )

    @classmethod
    def _is_numbers(cls, value: Any) -> bool:
        """Whether a value is a number, or a list of numbers nested to any depth."""
        # Python counts a bool as an int, but true and false aren't numbers in a spec
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        if not isinstance(value, list) or not value:
            return False
        return all(cls._is_numbers(item) for item in value)


"""
Following types into nested values
"""


def _union_members(annotation: Any) -> tuple[Any, ...]:
    """The types in a union, or the type itself when it isn't a union."""
    args = union_args(annotation)
    return args if args is not None else (annotation,)


def takes_function_config(annotation: Any) -> bool:
    """Whether this type only takes config items with a function, like a RewardConfig."""
    members = [
        member for member in _union_members(annotation) if member is not type(None)
    ]
    return bool(members) and all(
        is_typeddict(member) and member.__name__ in CONFIG_FN_CATEGORIES
        for member in members
    )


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


"""
Decoding, inside config()
"""


class Resolver:
    """
    Decodes manager arguments into Python objects.

    Args:
        registry: The catalog to look up class names in.
        objects: What a ``$ref`` can point to, by its ``$ref`` name. The environment adds each
                 manager to this dict when it builds the manager.
        num_envs: The number of environments, for ``$tensor`` values with ``per_env``.
    """

    def __init__(self, registry: Registry, objects: dict[str, Any], num_envs: int):
        self.registry = registry
        self.objects = objects
        self.num_envs = num_envs

    def args(
        self, args: dict[str, Any], params: dict[str, ParamInfo], where: str
    ) -> dict[str, Any]:
        """Decode a constructor's arguments, shaped by the types of its ``params``."""
        decoded = {}
        for name, value in args.items():
            annotation = params[name].annotation if name in params else None
            decoded[name] = self.decode(value, annotation, f"{where}.{name}")
        return decoded

    def decode(self, value: Any, annotation: Any, where: str) -> Any:
        """
        Decode one JSON value.

        Args:
            value: The value.
            annotation: The type of the parameter it's for, or None if the type isn't known.
            where: Where the value is in the spec, for errors.
        """
        tag = tag_of(value)
        if tag == "$ref":
            target = self.objects[value["$ref"]]
            # A `$ref` to a group is a list. A group of one becomes the object itself when the
            # argument takes one object. An event can also be given a larger group, and the
            # environment runs that event once for each object.
            is_group_of_one = isinstance(target, list) and len(target) == 1
            takes_one = annotation is not None and not takes_list(annotation)
            if is_group_of_one and takes_one:
                return target[0]
            return target
        if tag == "$fn":
            info = self.registry.function(value["$fn"])
            return info.cls(
                **self.args(value.get("args") or {}, info.params, f"{where}.args")
            )
        if tag == "$obj":
            info = self.registry.value(value["$obj"])
            return info.cls(
                **self.args(value.get("args") or {}, info.params, f"{where}.args")
            )
        if tag == "$tensor":
            tensor = torch.tensor(value["$tensor"], device=gs.device, dtype=gs.tc_float)
            is_per_env = value.get("per_env")
            if is_per_env:
                # Repeat along a new first dimension, and leave the tensor's own as they are
                own_repeats = [1] * tensor.dim()
                tensor = tensor.repeat(self.num_envs, *own_repeats)
            return tensor
        if tag == "$code":
            module_path, name = split_code_path(value["$code"])
            try:
                return getattr(importlib.import_module(module_path), name)
            except (ImportError, AttributeError) as error:
                raise SpecError(
                    f"couldn't import '{value['$code']}': {error}", where
                ) from error
        if isinstance(value, dict):
            hint_for = item_hints(annotation)
            return {
                key: self.decode(item, hint_for(key), f"{where}.{key}")
                for key, item in value.items()
            }
        if isinstance(value, list):
            hint_at = sequence_item_hint(annotation)
            items = [
                self.decode(item, hint_at(i), f"{where}[{i}]")
                for i, item in enumerate(value)
            ]
            # JSON has only lists, but some arguments are checked or used as tuples
            is_tuple = wants_tuple(annotation)
            return tuple(items) if is_tuple else items
        # JavaScript writes 1.0 as 1. A tensor made from integers is an integer tensor, which
        # float buffers reject.
        is_whole_float = type(value) is int and wants_float(annotation)
        return float(value) if is_whole_float else value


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
