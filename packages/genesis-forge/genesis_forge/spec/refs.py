"""
The tagged values in a spec's manager arguments (see :mod:`genesis_forge.spec.schema`): what a
``$ref`` can point to, and turning the arguments into Python objects. :class:`Resolver` does
that inside ``config()``, when the scene objects they refer to exist.
"""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import genesis as gs
import torch

from genesis_forge.mdp.curriculum import fn_param

from .registry import ConditionInfo, FunctionInfo, ParamInfo, Registry
from .schema import Spec, SpecError
from .type_hints import (
    item_hints,
    sequence_item_hint,
    takes_int_keys,
    takes_list,
    takes_only_whole_numbers,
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
            yield from iter_refs(value.get("args"))
            return
        for item in value.values():
            yield from iter_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from iter_refs(item)


def contains_tag(value: Any) -> bool:
    """Whether a value is tagged, like a ``$ref``, or has a tagged value anywhere inside it."""
    tag = tag_of(value)
    if tag is not None:
        return True
    if isinstance(value, dict):
        return any(contains_tag(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_tag(item) for item in value)
    return False


def item_functions(spec: Spec) -> dict[str, dict[str, Any]]:
    """
    The function of each manager item, as its ``$fn`` value. The key is its ``$ref`` name,
    ``<manager id>.<argument>.<item>``, like ``rewards.cfg.air_time``.
    """
    functions = {}
    for manager in spec.managers:
        for param, items in manager.args.items():
            if not isinstance(items, dict):
                continue
            for item_name, item in items.items():
                fn = item.get("fn") if isinstance(item, dict) else None
                fn_tag = tag_of(fn)
                if fn_tag == "$fn" and isinstance(fn["$fn"], str):
                    functions[f"{manager.id}.{param}.{item_name}"] = fn
    return functions


def manager_conditions(spec: Spec, registry: Registry) -> dict[str, ConditionInfo]:
    """
    The methods of the spec's managers that make a condition. The key is the ``$ref`` name,
    ``<manager id>.<method>``, like ``velocity_command.when_stopped``.
    """
    return {
        f"{manager.id}.{name}": condition
        for manager in spec.managers
        # Validation reports a class that isn't in the catalog
        if manager.cls in registry.managers
        for name, condition in registry.managers[manager.cls].conditions.items()
    }


def split_method(target: str, owners: Collection[str]) -> tuple[str, str | None]:
    """
    A ``$ref`` target, and the method if it's a method of one of ``owners``. For example,
    ``curriculum.cfg.terrain.subterrain`` is ``curriculum.cfg.terrain`` and ``subterrain``.

    Args:
        target: The ``$ref`` target.
        owners: The ``$ref`` names of the functions or managers whose methods to look for.
    """
    if target in owners:
        return target, None
    owner, _, method = target.rpartition(".")
    return (owner, method) if owner in owners else (target, None)


@dataclass(frozen=True)
class BuildPlan:
    """What ``config()`` makes, and in which order."""

    #: The manager ids and the ``$ref`` names of the shared functions, in the order to make them
    order: list[str]
    #: The functions that a ``$ref`` points to, by their ``$ref`` names. They're made on their
    #: own, so they can be given to both their manager and whatever refers to them.
    functions: dict[str, dict[str, Any]]
    #: The arguments of each manager, by its id. Each shared function in them is a ``$ref``.
    manager_args: dict[str, dict[str, Any]]


def build_plan(spec: Spec) -> BuildPlan:
    """
    Plan the managers and shared functions. Each one comes after everything it refers to.
    Otherwise, they keep the spec's order.

    Raises:
        SpecError: If they refer to each other in a cycle.
    """
    functions = item_functions(spec)
    targets = [
        target
        for manager in spec.managers
        for target in iter_refs(manager.args)
        if isinstance(target, str)
    ]
    shared_names = {split_method(target, functions)[0] for target in targets}
    shared = {name: fn for name, fn in functions.items() if name in shared_names}

    # What each manager and shared function is made from. A shared function goes before its
    # manager, which takes it as an argument.
    sources: dict[str, Any] = {}
    manager_args = {}
    for manager in spec.managers:
        args = _with_shared_refs(manager.id, manager.args, shared)
        for name in shared:
            is_in_manager = name.partition(".")[0] == manager.id
            if is_in_manager:
                sources[name] = shared[name].get("args")
        sources[manager.id] = args
        manager_args[manager.id] = args
    return BuildPlan(_dependency_order(sources, shared), shared, manager_args)


def _with_shared_refs(
    manager_id: str, args: dict[str, Any], shared: Mapping[str, Any]
) -> dict[str, Any]:
    """A copy of a manager's arguments, with a ``$ref`` in place of each shared function."""
    replaced = dict(args)
    for ref in shared:
        owner_id, param, item_name = ref.split(".", 2)
        if owner_id != manager_id:
            continue
        item = {**replaced[param][item_name], "fn": {"$ref": ref}}
        replaced[param] = {**replaced[param], item_name: item}
    return replaced


def _dependency_order(
    sources: Mapping[str, Any], shared: Mapping[str, Any]
) -> list[str]:
    """The names in ``sources``, each after the ones that its value refers to."""
    dependencies: dict[str, set[str]] = {}
    for name, value in sources.items():
        targets = {
            split_method(target, sources)[0]
            for target in iter_refs(value)
            if isinstance(target, str)
        }
        # check_managers reports a manager that refers to itself
        is_manager = name not in shared
        if is_manager:
            targets.discard(name)
        dependencies[name] = targets & set(sources)

    order: list[str] = []
    while len(order) < len(sources):
        waiting = [name for name in sources if name not in order]
        ordered = set(order)
        ready = [name for name in waiting if dependencies[name] <= ordered]
        if not ready:
            raise SpecError(
                f"these managers refer to each other in a cycle: {sorted(waiting)}",
                "managers",
            )
        order.append(ready[0])
    return order


def manager_order(spec: Spec) -> list[str]:
    """
    The manager ids, in the order to construct the managers. Each manager comes after the
    managers it refers to. Otherwise, they keep the spec's order.

    Raises:
        SpecError: If managers refer to each other in a cycle.
    """
    plan = build_plan(spec)
    return [name for name in plan.order if name in plan.manager_args]


def typed_params(
    info: FunctionInfo,
    args: Mapping[str, Any],
    functions: Mapping[str, dict[str, Any]],
    registry: Registry,
) -> dict[str, ParamInfo]:
    """
    A function's parameters, with the types they have for these arguments. They only depend on
    the arguments for ``fn_param``, whose values have the type of the parameter they change.

    Args:
        info: The function.
        args: Its arguments, as the spec has them.
        functions: The functions a ``$ref`` can point to, from :func:`item_functions`.
        registry: The catalog.
    """
    changes_a_param = issubclass(info.cls, fn_param)
    if not changes_a_param:
        return info.params
    target_tag = tag_of(args.get("target"))
    target = args["target"]["$ref"] if target_tag == "$ref" else None
    target_fn = functions.get(target) if isinstance(target, str) else None
    target_info = registry.functions.get(target_fn["$fn"]) if target_fn else None
    param_name = args.get("param")
    is_known = (
        target_info is not None
        and isinstance(param_name, str)
        and param_name in target_info.params
    )
    if not is_known:
        return info.params
    value_type = target_info.params[param_name].annotation
    annotations = {"iterations": dict[int, value_type]}
    is_whole = takes_only_whole_numbers(value_type)
    if is_whole:
        # Adding a float would turn the setting into one, and then it can't be a size or an index
        amount_type = int | tuple[int, int] | None
        annotations |= {"increment": amount_type, "limit": amount_type}
    changed = {
        name: dataclasses.replace(info.params[name], annotation=annotation)
        for name, annotation in annotations.items()
    }
    return {**info.params, **changed}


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
        functions: The functions of the manager items, from :func:`item_functions`.
        conditions: The managers' methods that make a condition, from
                    :func:`manager_conditions`.
    """

    def __init__(
        self,
        registry: Registry,
        objects: dict[str, Any],
        num_envs: int,
        functions: Mapping[str, dict[str, Any]] | None = None,
        conditions: Mapping[str, ConditionInfo] | None = None,
    ):
        self.registry = registry
        self.objects = objects
        self.num_envs = num_envs
        self.functions = functions or {}
        self.conditions = conditions or {}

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
            if value["$ref"] in self.conditions:
                return self._condition(value, where)
            return self._ref(value["$ref"], annotation)
        if tag == "$fn":
            info = self.registry.function(value["$fn"])
            args = value.get("args") or {}
            params = typed_params(info, args, self.functions, self.registry)
            return self._construct(info.cls, args, params, where)
        if tag == "$obj":
            info = self.registry.value(value["$obj"])
            args = value.get("args") or {}
            return self._construct(info.cls, args, info.params, where)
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
        name, method = split_method(name, self.functions)
        target = self.objects[name]
        if method is not None:
            return getattr(target, method)
        # A `$ref` to a group is a list. A group of one becomes the object itself when the
        # argument takes one object. An event can also be given a larger group, and the
        # environment runs that event once for each object.
        is_group_of_one = isinstance(target, list) and len(target) == 1
        takes_one = annotation is not None and not takes_list(annotation)
        if is_group_of_one and takes_one:
            return target[0]
        return target

    def _condition(self, value: dict[str, Any], where: str) -> Any:
        """Call a manager's method that makes a condition, with its decoded ``args``."""
        name = value["$ref"]
        manager_id, _, method = name.rpartition(".")
        make_condition = getattr(self.objects[manager_id], method)
        params = self.conditions[name].params
        return make_condition(
            **self.args(value.get("args") or {}, params, f"{where}.args")
        )

    def _construct(
        self,
        cls: type,
        args: dict[str, Any],
        params: dict[str, ParamInfo],
        where: str,
    ) -> Any:
        """Construct the class of an ``$fn`` or ``$obj``, with its decoded ``args``."""
        return cls(**self.args(args, params, f"{where}.args"))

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
        has_int_keys = takes_int_keys(annotation)
        return {
            int(key) if has_int_keys else key: self.decode(
                item, hint_for(key), f"{where}.{key}"
            )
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
