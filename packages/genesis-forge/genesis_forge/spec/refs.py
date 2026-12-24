"""
Turning a spec's manager arguments into Python objects, and checking them first.

Arguments are written as JSON with a few tagged values (see :mod:`genesis_forge.spec.schema`).
:func:`validate` checks them against the :class:`~genesis_forge.spec.registry.Registry` without
building anything, so the studio can report every mistake at once. :class:`Resolver` decodes
them inside ``config()``, when the scene objects they refer to exist.
"""

from __future__ import annotations

import importlib
import logging
import re
import typing
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, get_args, get_origin

from .registry import (
    CONFIG_FN_CATEGORIES,
    ManagerInfo,
    Registry,
    is_typeddict,
    option_enum,
    ref_kinds,
    union_args,
)
from .schema import SensorSpec, Spec, SpecError

logger = logging.getLogger(__name__)

TAGS = ("$ref", "$fn", "$obj", "$tensor", "$code")

# "my_pkg.module:name" or "my_pkg.module.name"
CODE_PATH = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*[:.][A-Za-z_]\w*")

# One reward and one termination manager per env, enforced by ManagedEnvironment.add_manager
SINGLETON_MANAGER_TYPES = ("reward", "termination")

# The MDP functions an EventManager runs, the only ones that run once per object of a group
EVENT_CATEGORIES = ("startup", "reset", "event", "duration_event")


def tag_of(value: Any) -> str | None:
    """The tag of a tagged value, or None for plain JSON."""
    if isinstance(value, dict):
        for tag in TAGS:
            if tag in value:
                return tag
    return None


def split_code_path(path: str) -> tuple[str, str]:
    """A ``$code`` path's module and name, from ``"module:name"`` or ``"module.name"``."""
    module, sep, name = path.partition(":")
    if not sep:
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
    The manager ids in the order to construct them: every manager after the ones it refers to,
    and otherwise in the order the spec lists them.

    Raises:
        SpecError: If managers refer to each other in a cycle.
    """
    ids = [manager.id for manager in spec.managers]
    depends = {
        manager.id: {
            ref for ref in iter_refs(manager.args) if ref in ids and ref != manager.id
        }
        for manager in spec.managers
    }
    order: list[str] = []
    while len(order) < len(ids):
        ready = next(
            (i for i in ids if i not in order and depends[i] <= set(order)),
            None,
        )
        if ready is None:
            cycle = sorted(i for i in ids if i not in order)
            raise SpecError(
                f"these managers refer to each other in a cycle: {cycle}", "managers"
            )
        order.append(ready)
    return order


def scene_ref_kinds(spec: Spec) -> dict[str, frozenset[str]]:
    """What each scene ``$ref`` target is, by class name."""
    kinds = {"robot": frozenset({"RigidEntity"}), "terrain": frozenset({"RigidEntity"})}
    if spec.scene.terrain.type == "layout":
        kinds["terrain_layout"] = frozenset({"TerrainLayout"})
    for name, sensor in spec.scene.sensors.items():
        kinds[f"sensors.{name}"] = frozenset({sensor.kind})
    for name in spec.scene.objects:
        kinds[f"objects.{name}"] = frozenset({"RigidEntity"})
    return kinds


def object_groups(spec: Spec) -> dict[str, int]:
    """How many objects each ``objects.<name>`` target is."""
    return {f"objects.{name}": obj.count for name, obj in spec.scene.objects.items()}


def fanned_out(item: Any, groups: Mapping[str, int]) -> str | None:
    """
    The object group an event runs once for each object of, or None: an event config item
    whose function's ``entity`` is a ``$ref`` to a group of more than one.

    Its copies are named ``<event>_<i>``, the way you'd write them in code with a dict
    comprehension over the objects.
    """
    fn = item.get("fn") if isinstance(item, dict) else None
    if tag_of(fn) != "$fn":
        return None
    args = fn.get("args")
    entity = args.get("entity") if isinstance(args, dict) else None
    target = entity["$ref"] if tag_of(entity) == "$ref" else None
    if not isinstance(target, str):
        return None
    return target if groups.get(target, 1) > 1 else None


def takes_list(annotation: Any) -> bool:
    """Whether a parameter of this type takes a list, like ``RigidEntity | list[RigidEntity]``."""
    return any(
        get_origin(m) in (list, tuple, Sequence) or m in (list, tuple)
        for m in _union_members(annotation)
    )


"""
Validation
"""


def validate(spec: Spec, registry: Registry | None = None) -> list[SpecError]:
    """
    Check a spec without building it.

    Returns every problem found, rather than stopping at the first, so they can all be shown
    together. An empty list means the spec should build, as far as can be told without Genesis.
    """
    registry = registry or Registry(spec.imports)
    checker = _Checker(spec, registry)
    checker.check()
    return checker.errors


class _Checker:
    def __init__(self, spec: Spec, registry: Registry):
        self.spec = spec
        self.registry = registry
        self.errors: list[SpecError] = []
        self.targets: dict[str, frozenset[str]] = scene_ref_kinds(spec)
        self.groups = object_groups(spec)
        for manager in spec.managers:
            try:
                cls = registry.manager(manager.cls).cls
                self.targets[manager.id] = frozenset(c.__name__ for c in cls.__mro__)
            except SpecError:
                # Reported when the manager itself is checked
                self.targets[manager.id] = frozenset()

    def error(self, message: str, where: str) -> None:
        self.errors.append(SpecError(message, where))

    def check(self) -> None:
        try:
            manager_order(self.spec)
        except SpecError as e:
            self.errors.append(e)

        self.check_scene()
        self.check_managers()

    def check_managers(self) -> None:
        seen_types: dict[str, str] = {}
        for i, manager in enumerate(self.spec.managers):
            where = f"managers[{i}] ({manager.id})"
            try:
                info = self.registry.manager(manager.cls)
            except SpecError as e:
                self.error(str(e), where)
                continue
            if info.type in SINGLETON_MANAGER_TYPES:
                if info.type in seen_types:
                    self.error(
                        f"only one {info.type} manager is allowed, '{seen_types[info.type]}' "
                        "is already one",
                        where,
                    )
                seen_types[info.type] = manager.id
            if manager.id in list(iter_refs(manager.args)):
                self.error("a manager can't refer to itself", where)
            self.check_args(manager.args, info.params, info.accepts_extra, where)
            if info.type == "event":
                for mode in ("on_startup", "on_reset", "on_interval", "cfg"):
                    self.check_events(manager.args.get(mode), mode, f"{where}.{mode}")

    def check_scene(self) -> None:
        scene = self.spec.scene
        # The spec sets these in fields of its own, so they aren't options as well
        morph = self.registry.morphs[scene.robot.morph].cls
        self.check_options(
            scene.robot.options, morph, {"file", "pos", "quat"}, "scene.robot.options"
        )
        for key in ("sim", "rigid"):
            options_class = self.registry.options[key].cls
            self.check_options(
                getattr(scene, key), options_class, {"dt"}, f"scene.{key}"
            )
        for name, sensor in scene.sensors.items():
            self.check_sensor(sensor, f"scene.sensors.{name}")
        self.check_terrain()

    def check_terrain(self) -> None:
        terrain = self.spec.scene.terrain
        layout = self.registry.terrain_layout
        options = {k: p for k, p in layout.params.items() if k not in ("scene", "grid")}
        self.check_args(terrain.options, options, False, "scene.terrain.options")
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
        options = {k: v for k, v in sensor.options.items() if k != "pattern"}
        placement = {"entity_idx", "link_idx_local", "pos_offset", "euler_offset"}
        self.check_options(options, info.cls, placement, f"{where}.options")
        if not info.patterns:
            if "pattern" in sensor.options:
                self.error(f"a {sensor.type} takes no pattern", f"{where}.options")
            return
        if "pattern" not in sensor.options:
            if info.cls.model_fields["pattern"].is_required():
                self.error("'pattern' is required", f"{where}.options")
            return
        patterns = {name: self.registry.patterns[name] for name in info.patterns}
        self.check_typed(
            sensor.options["pattern"], patterns, "pattern", f"{where}.options.pattern"
        )

    def check_typed(
        self, value: Any, kinds: Mapping[str, ManagerInfo], noun: str, where: str
    ) -> None:
        """Check a ``{"type": "<class>", ...its arguments}``, for one of ``kinds``."""
        kind = value.get("type") if isinstance(value, dict) else None
        if not isinstance(kind, str) or kind not in kinds:
            self.error(
                f"unknown {noun} {kind!r}, expected one of {sorted(kinds)}",
                where,
            )
            return
        args = {k: v for k, v in value.items() if k != "type"}
        info = kinds[kind]
        self.check_args(args, info.params, info.accepts_extra, where)

    def check_options(
        self, options: dict[str, Any], cls: type, left_out: set[str], where: str
    ) -> None:
        """
        Check the options of one of Genesis's option classes: their names, and the names of
        its enums' members.
        """
        known = set(cls.model_fields) - left_out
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
        params: dict,
        accepts_extra: bool,
        where: str,
        one_each: str | None = None,
    ) -> None:
        """``one_each`` is an argument that may be a group, which runs it once for each."""
        if not isinstance(args, dict):
            self.error(f"'args' must be an object, got {args!r}", where)
            return
        # Exported code writes them as keyword arguments
        for name in args:
            if not name.isidentifier():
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
                    args[name], param.annotation, f"{where}.{name}", name == one_each
                )
            elif param.required:
                self.error(f"'{name}' is required", where)

    def check_value(
        self, value: Any, annotation: Any, where: str, one_each: bool = False
    ) -> None:
        tag = tag_of(value)
        if tag in ("$ref", "$fn", "$obj") and not isinstance(value[tag], str):
            self.error(f"'{tag}' must be a name, got {value[tag]!r}", where)
        elif tag == "$ref":
            self.check_ref(value["$ref"], annotation, where, one_each)
        elif tag == "$fn":
            try:
                info = self.registry.function(value["$fn"])
            except SpecError as e:
                self.error(str(e), where)
                return
            self.check_args(
                value.get("args") or {},
                info.params,
                False,
                f"{where}.args",
                one_each="entity" if info.category in EVENT_CATEGORIES else None,
            )
        elif tag == "$obj":
            try:
                info = self.registry.value(value["$obj"])
            except SpecError as e:
                self.error(str(e), where)
                return
            self.check_args(
                value.get("args") or {}, info.params, False, f"{where}.args"
            )
        elif tag == "$tensor":
            if not self._is_numbers(value["$tensor"]):
                self.error(
                    "'$tensor' must be a number or a (nested) list of numbers", where
                )
        elif tag == "$code":
            path = value["$code"]
            if not isinstance(path, str) or not CODE_PATH.fullmatch(path):
                self.error(
                    f"'$code' must be an import path like 'my_pkg.module:name', got {path!r}",
                    where,
                )
        elif isinstance(value, dict):
            if "fn" not in value and takes_function_config(annotation):
                self.error("'fn' is required", where)
            hints = item_hints(annotation)
            for key, item in value.items():
                self.check_value(item, hints(key), f"{where}.{key}")
        elif isinstance(value, list):
            item_hint = sequence_item_hint(annotation)
            for i, item in enumerate(value):
                self.check_value(item, item_hint(i), f"{where}[{i}]")

    def check_ref(
        self, target: Any, annotation: Any, where: str, one_each: bool = False
    ) -> None:
        if target not in self.targets:
            self.error(f"'$ref' to '{target}', which isn't in the spec", where)
            return
        allowed = ref_kinds(annotation)
        target_kinds = self.targets[target]
        if allowed and target_kinds and not (allowed & target_kinds):
            self.error(
                f"'{target}' can't be used here: expected {' or '.join(sorted(allowed))}",
                where,
            )
        count = self.groups.get(target, 1)
        if (
            count > 1
            and not one_each
            and annotation is not None
            and not takes_list(annotation)
        ):
            self.error(
                f"'{target}' is {count} objects, and this takes one. Only an event's "
                "entity can be a group, which runs the event once for each object.",
                where,
            )

    def check_events(self, cfg: Any, mode: str, where: str) -> None:
        """
        A duration event needs a duration, and nothing else may have one. Only an interval
        event, in ``on_interval`` or the deprecated ``cfg``, can last.
        """
        if not isinstance(cfg, dict):
            return
        for name, item in cfg.items():
            fn = item.get("fn") if isinstance(item, dict) else None
            function = fn["$fn"] if tag_of(fn) == "$fn" else None
            if not isinstance(function, str) or function not in self.registry.functions:
                continue
            is_duration = (
                self.registry.functions[fn["$fn"]].category == "duration_event"
            )
            has_duration = "duration_range_s" in item
            if is_duration and mode in ("on_startup", "on_reset"):
                self.error(
                    f"'{fn['$fn']}' is a duration event, which only runs on an interval: "
                    "move it to 'on_interval'",
                    f"{where}.{name}",
                )
            elif is_duration and not has_duration:
                self.error(
                    f"'{fn['$fn']}' is a duration event, so it needs a 'duration_range_s'",
                    f"{where}.{name}",
                )
            elif has_duration and not is_duration:
                self.error(
                    f"'duration_range_s' is only for duration events, and '{fn['$fn']}' isn't one",
                    f"{where}.{name}",
                )

    @classmethod
    def _is_numbers(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        return (
            isinstance(value, list)
            and bool(value)
            and all(cls._is_numbers(v) for v in value)
        )


"""
Following types into nested values
"""


def _union_members(annotation: Any) -> tuple[Any, ...]:
    args = union_args(annotation)
    return args if args is not None else (annotation,)


def takes_function_config(annotation: Any) -> bool:
    """Whether this type is only config items with a function, like a RewardConfig."""
    members = [m for m in _union_members(annotation) if m is not type(None)]
    return bool(members) and all(
        is_typeddict(m) and m.__name__ in CONFIG_FN_CATEGORIES for m in members
    )


def item_hints(annotation: Any):
    """For a dict value: a function from a key to the type of its value."""
    for member in _union_members(annotation):
        if is_typeddict(member):
            try:
                hints = typing.get_type_hints(member)
            except (NameError, TypeError, SyntaxError) as e:
                logger.warning("couldn't read the types in %s: %s", member.__name__, e)
                hints = {}
            return lambda key, hints=hints: _strip_required(hints.get(key))
        origin = get_origin(member)
        if origin in (dict, Mapping) or (
            isinstance(origin, type) and issubclass(origin, Mapping)
        ):
            args = get_args(member)
            return lambda key, args=args: args[1] if args else None
    return lambda key: None


def sequence_item_hint(annotation: Any):
    """For a list value: a function from an index to the type of that item."""
    for member in _union_members(annotation):
        origin = get_origin(member)
        args = get_args(member)
        if origin is tuple and args:
            if len(args) == 2 and args[1] is Ellipsis:
                return lambda i, args=args: args[0]
            return lambda i, args=args: args[i] if i < len(args) else None
        if origin in (list, Sequence, set, frozenset) and args:
            return lambda i, args=args: args[0]
    return lambda i: None


def _strip_required(hint: Any) -> Any:
    if get_origin(hint) in (typing.NotRequired, typing.Required):
        return get_args(hint)[0]
    return hint


"""
Decoding, inside config()
"""


class Resolver:
    """
    Decodes manager arguments into Python objects.

    Args:
        registry: Where class names are looked up.
        objects: What a ``$ref`` can point to, by id. Managers are added as they're built.
        num_envs: The number of environments, for ``$tensor`` values with ``per_env``.
    """

    def __init__(self, registry: Registry, objects: dict[str, Any], num_envs: int):
        self.registry = registry
        self.objects = objects
        self.num_envs = num_envs

    def args(self, args: dict[str, Any], params: dict, where: str) -> dict[str, Any]:
        """Decode a constructor's arguments, using its params' types to shape them."""
        return {
            name: self.decode(
                value,
                params[name].annotation if name in params else None,
                f"{where}.{name}",
            )
            for name, value in args.items()
        }

    def decode(self, value: Any, annotation: Any, where: str) -> Any:
        tag = tag_of(value)
        if tag == "$ref":
            target = self.objects[value["$ref"]]
            # A `$ref` to a group is a list. A group of one becomes the object itself when the
            # argument takes one object. An event can also be given a larger group, and the
            # environment runs that event once for each object.
            if (
                isinstance(target, list)
                and len(target) == 1
                and annotation is not None
                and not takes_list(annotation)
            ):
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
            import genesis as gs
            import torch

            tensor = torch.tensor(value["$tensor"], device=gs.device, dtype=gs.tc_float)
            if value.get("per_env"):
                tensor = tensor.repeat(self.num_envs, *([1] * tensor.dim()))
            return tensor
        if tag == "$code":
            module_path, name = split_code_path(value["$code"])
            try:
                return getattr(importlib.import_module(module_path), name)
            except (ImportError, AttributeError) as e:
                raise SpecError(
                    f"couldn't import '{value['$code']}': {e}", where
                ) from e
        if isinstance(value, dict):
            hints = item_hints(annotation)
            return {
                key: self.decode(item, hints(key), f"{where}.{key}")
                for key, item in value.items()
            }
        if isinstance(value, list):
            item_hint = sequence_item_hint(annotation)
            items = [
                self.decode(item, item_hint(i), f"{where}[{i}]")
                for i, item in enumerate(value)
            ]
            # JSON has only lists, but some arguments are checked or used as tuples
            return tuple(items) if wants_tuple(annotation) else items
        # JavaScript writes 1.0 as 1. A tensor made from integers is an integer tensor, which
        # float buffers reject.
        if type(value) is int and wants_float(annotation):
            return float(value)
        return value


def wants_tuple(annotation: Any) -> bool:
    members = _union_members(annotation)
    has_tuple = any(get_origin(m) is tuple or m is tuple for m in members)
    has_list = any(get_origin(m) in (list, Sequence) or m is list for m in members)
    return has_tuple and not has_list


def wants_float(annotation: Any) -> bool:
    members = _union_members(annotation)
    return float in members and int not in members
