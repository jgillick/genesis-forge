"""
The tagged values in a spec's manager arguments (see :mod:`genesis_forge.spec.schema`): what a
``$ref`` can point to, and turning the arguments into Python objects. :class:`Resolver` does
that inside ``config()``, when the scene objects they refer to exist.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Mapping
from typing import Any

import genesis as gs
import torch

from .registry import FunctionInfo, ManagerInfo, ParamInfo, Registry
from .schema import Spec, SpecError
from .type_hints import (
    item_hints,
    sequence_item_hint,
    takes_list,
    wants_float,
    wants_tuple,
)

TAGS = ("$ref", "$fn", "$obj", "$tensor", "$code")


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
            return self._ref(value["$ref"], annotation)
        if tag == "$fn":
            info = self.registry.function(value["$fn"])
            return self._construct(info, value, where)
        if tag == "$obj":
            info = self.registry.value(value["$obj"])
            return self._construct(info, value, where)
        if tag == "$tensor":
            return self._tensor(value)
        if tag == "$code":
            return self._code(value["$code"], where)
        if isinstance(value, dict):
            return self._dict(value, annotation, where)
        if isinstance(value, list):
            return self._list(value, annotation, where)
        # JavaScript writes 1.0 as 1. A tensor made from integers is an integer tensor, which
        # float buffers reject.
        is_whole_float = type(value) is int and wants_float(annotation)
        return float(value) if is_whole_float else value

    def _ref(self, name: str, annotation: Any) -> Any:
        target = self.objects[name]
        # A `$ref` to a group is a list. A group of one becomes the object itself when the
        # argument takes one object. An event can also be given a larger group, and the
        # environment runs that event once for each object.
        is_group_of_one = isinstance(target, list) and len(target) == 1
        takes_one = annotation is not None and not takes_list(annotation)
        if is_group_of_one and takes_one:
            return target[0]
        return target

    def _construct(
        self, info: FunctionInfo | ManagerInfo, value: dict[str, Any], where: str
    ) -> Any:
        """Construct the class of an ``$fn`` or ``$obj``, with its decoded ``args``."""
        args = self.args(value.get("args") or {}, info.params, f"{where}.args")
        return info.cls(**args)

    def _tensor(self, value: dict[str, Any]) -> torch.Tensor:
        tensor = torch.tensor(value["$tensor"], device=gs.device, dtype=gs.tc_float)
        is_per_env = value.get("per_env")
        if is_per_env:
            # Repeat along a new first dimension, and leave the tensor's own as they are
            own_repeats = [1] * tensor.dim()
            tensor = tensor.repeat(self.num_envs, *own_repeats)
        return tensor

    def _code(self, path: str, where: str) -> Any:
        module_path, name = split_code_path(path)
        try:
            return getattr(importlib.import_module(module_path), name)
        except (ImportError, AttributeError) as error:
            raise SpecError(f"couldn't import '{path}': {error}", where) from error

    def _dict(
        self, value: dict[str, Any], annotation: Any, where: str
    ) -> dict[str, Any]:
        hint_for = item_hints(annotation)
        return {
            key: self.decode(item, hint_for(key), f"{where}.{key}")
            for key, item in value.items()
        }

    def _list(
        self, value: list[Any], annotation: Any, where: str
    ) -> list[Any] | tuple[Any, ...]:
        hint_at = sequence_item_hint(annotation)
        items = [
            self.decode(item, hint_at(i), f"{where}[{i}]")
            for i, item in enumerate(value)
        ]
        # JSON has only lists, but some arguments are checked or used as tuples
        is_tuple = wants_tuple(annotation)
        return tuple(items) if is_tuple else items
