"""
Bringing a spec written for an older ``schema_version`` up to date.

A spec is upgraded when it's read, so one saved by an older studio still loads, trains and
exports. The studio saves it in the new form the next time it's edited.

Version 2 follows genesis-forge 1.3, which deprecated the ``EntityManager``:

- Its ``on_reset`` items move to the ``EventManager``'s ``on_reset``, and each function is
  given the entity the manager held as its ``entity``.
- A built-in function or manager that read the entity through it, as ``entity_manager``, is
  given the entity itself, as ``entity``.
- The ``EntityManager`` is then removed, unless something it can't be taken out of, like a
  function of your own, still refers to it.
- The ``EventManager``'s ``cfg`` is now ``on_interval``.
- Functions and options 1.3 renamed get their new names.
"""

from __future__ import annotations

import copy
from typing import Any

# A function the robot is the default entity for needs no entity of its own
ROBOT = {"$ref": "robot"}

# Built-in functions 1.3 renamed, and the params each one renamed along with it
RENAMED_FUNCTIONS: dict[str, tuple[str, dict[str, str]]] = {
    "observations.dof_power": ("observations.entity_dof_power", {}),
    "reset.randomize_link_mass_shift": (
        "randomize.link_mass_shift",
        {"link_name": "link_names"},
    ),
}

# Manager arguments 1.3 renamed, by manager class
RENAMED_ARGS: dict[str, dict[str, str]] = {
    "EventManager": {"cfg": "on_interval"},
    "VelocityCommandManager": {"standing_probability": "stopped_probability"},
}

# Debug visualizer settings 1.3 renamed, and the ones it dropped: everything is now drawn in
# every rendered environment, on every step
RENAMED_VISUALIZER_KEYS = {
    "standing_color": "stopped_color",
    "standing_ball_radius": "stopped_ball_radius",
}
DROPPED_VISUALIZER_KEYS = ("envs_idx", "fps")


def upgrade(data: dict[str, Any]) -> dict[str, Any]:
    """
    A copy of a spec's JSON brought up to the current ``schema_version``. One that's
    already current, or that's too malformed to upgrade, comes back unchanged, for
    :meth:`Spec.from_dict` to read or report on.
    """
    if data.get("schema_version") == 1 and isinstance(data.get("managers", []), list):
        data = _from_1(copy.deepcopy(data))
    return data


def _from_1(data: dict[str, Any]) -> dict[str, Any]:
    managers = [m for m in data.setdefault("managers", []) if isinstance(m, dict)]
    custom = set(data.get("imports") or [])

    def is_builtin(name: Any) -> bool:
        # Your own functions and managers are named by their module, which is in imports
        return isinstance(name, str) and name.rpartition(".")[0] not in custom

    entity_managers = {
        m["id"]: m
        for m in managers
        if m.get("class") == "EntityManager" and isinstance(m.get("args"), dict)
    }
    entity_of = {
        manager_id: m["args"].get("entity", ROBOT)
        for manager_id, m in entity_managers.items()
    }

    # The reset items move to the EventManager, or a new one in the first EntityManager's place
    resets: dict[str, Any] = {}
    for manager_id, manager in entity_managers.items():
        on_reset = manager["args"].get("on_reset") or {}
        # A plain function took the entity as an argument, which an event isn't passed
        if not isinstance(on_reset, dict) or not all(
            _is_constructed(item) for item in on_reset.values()
        ):
            continue
        for name, item in on_reset.items():
            args = item["fn"].setdefault("args", {})
            if "entity" not in args and entity_of[manager_id] != ROBOT:
                args["entity"] = entity_of[manager_id]
            resets[name if name not in resets else f"{manager_id}_{name}"] = item
        manager["args"].pop("on_reset", None)
    if resets:
        events = next((m for m in managers if m.get("class") == "EventManager"), None)
        if events is None:
            ids = {m.get("id") for m in managers}
            events = {
                "id": _free_id("events", ids),
                "class": "EventManager",
                "args": {},
            }
            first = next(
                i
                for i, m in enumerate(data["managers"])
                if m.get("id") in entity_managers
            )
            data["managers"].insert(first, events)
        events.setdefault("args", {})
        events["args"]["on_reset"] = {
            **resets,
            **(events["args"].get("on_reset") or {}),
        }

    for manager in data["managers"]:
        if not isinstance(manager, dict):
            continue
        cls = manager.get("class")
        args = manager.get("args")
        if not isinstance(args, dict):
            continue
        if is_builtin(cls):
            for old, new in RENAMED_ARGS.get(cls, {}).items():
                if old in args and new not in args:
                    args[new] = args.pop(old)
            _entity_for_manager(args, entity_of)
            visualizer = args.get("debug_visualizer_cfg")
            if isinstance(visualizer, dict):
                _upgrade_visualizer(visualizer)
        _upgrade_functions(args, entity_of, is_builtin)

    # An EntityManager goes once nothing refers to it
    still_used = set()
    for manager in data["managers"]:
        if isinstance(manager, dict):
            still_used.update(_refs(manager.get("args")))
    data["managers"] = [
        m
        for m in data["managers"]
        if not (
            isinstance(m, dict)
            and m.get("id") in entity_managers
            and m["id"] not in still_used
            and not m["args"].get("on_reset")
        )
    ]
    data["schema_version"] = 2
    return data


def _is_constructed(item: Any) -> bool:
    """A config item whose function is constructed from the spec, so it can take an entity."""
    return (
        isinstance(item, dict)
        and isinstance(item.get("fn"), dict)
        and "$fn" in item["fn"]
    )


def _entity_for_manager(args: dict[str, Any], entity_of: dict[str, Any]) -> None:
    """Swap an ``entity_manager`` argument for the entity it held."""
    ref = args.get("entity_manager")
    target = ref.get("$ref") if isinstance(ref, dict) else None
    if target not in entity_of:
        return
    del args["entity_manager"]
    if "entity" not in args and entity_of[target] != ROBOT:
        args["entity"] = entity_of[target]


def _upgrade_functions(value: Any, entity_of: dict[str, Any], is_builtin) -> None:
    """Upgrade every constructed function in a manager's arguments, however deep."""
    if isinstance(value, list):
        for item in value:
            _upgrade_functions(item, entity_of, is_builtin)
        return
    if not isinstance(value, dict):
        return
    name = value.get("$fn")
    if name in RENAMED_FUNCTIONS:
        value["$fn"], renamed = RENAMED_FUNCTIONS[name]
        args = value.get("args") or {}
        for old, new in renamed.items():
            if old in args and new not in args:
                args[new] = args.pop(old)
    if name is not None and is_builtin(name) and isinstance(value.get("args"), dict):
        _entity_for_manager(value["args"], entity_of)
    for item in value.values():
        _upgrade_functions(item, entity_of, is_builtin)


def _upgrade_visualizer(cfg: dict[str, Any]) -> None:
    for old, new in RENAMED_VISUALIZER_KEYS.items():
        if old in cfg and new not in cfg:
            cfg[new] = cfg.pop(old)
    for key in DROPPED_VISUALIZER_KEYS:
        cfg.pop(key, None)


def _refs(value: Any):
    """Every id a value refers to with a $ref."""
    if isinstance(value, dict):
        if isinstance(value.get("$ref"), str):
            yield value["$ref"]
        for item in value.values():
            yield from _refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from _refs(item)


def _free_id(base: str, taken: set[Any]) -> str:
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate
