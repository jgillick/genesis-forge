"""Checks a spec against the catalog, without building anything."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from .curriculum_checks import CurriculumChecks
from .refs import (
    contains_tag,
    fanned_out,
    item_functions,
    iter_refs,
    manager_conditions,
    manager_order,
    object_groups,
    scene_ref_kinds,
    split_method,
    tag_of,
    typed_params,
)
from .registry import GENESIS_OPTIONS, ManagerInfo, ParamInfo, Registry, option_enum
from .schema import ManagerSpec, SensorSpec, Spec, SpecError, split_type
from .type_hints import (
    CONDITION_KIND,
    METHOD_KIND,
    item_hints,
    ref_kinds,
    sequence_item_hint,
    takes_function_config,
    takes_int_keys,
    takes_list,
)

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
        #: The function of each manager item, by its $ref name
        self.functions = item_functions(spec)
        self._add_function_targets()
        #: The managers' methods that make a condition, by their $ref names
        self.conditions = manager_conditions(spec, registry)
        for name in self.conditions:
            self.targets[name] = frozenset({CONDITION_KIND})
        self.curriculum = CurriculumChecks(spec, registry, self.functions)

    def _add_function_targets(self) -> None:
        """Add the managers' functions, and the methods of them that a $ref can point to."""
        for name, fn in self.functions.items():
            info = self.registry.functions.get(fn["$fn"])
            if info is None:
                # check_fn reports the unknown function
                self.targets[name] = frozenset()
                continue
            self.targets[name] = frozenset(base.__name__ for base in info.cls.__mro__)
            for method in info.methods:
                self.targets[f"{name}.{method}"] = frozenset({METHOD_KIND})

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
            self.check_item_names(manager)
            targets = [
                split_method(target, (manager.id,))[0]
                for target in iter_refs(manager.args)
                if isinstance(target, str)
            ]
            if manager.id in targets:
                self.error("a manager can't refer to itself", where)
            self.check_args(manager.args, info.params, info.accepts_extra, where)
            if info.type == "event":
                for mode in EVENT_MODES:
                    self.check_events(manager.args.get(mode), mode, f"{where}.{mode}")
            if info.type == "curriculum":
                self.check_curriculum(manager.args.get("cfg"), f"{where}.cfg")

    def check_item_names(self, manager: ManagerSpec) -> None:
        """
        Check that no function's item has a dot in its name. In a ``$ref`` to an item, a dot
        after the name starts the name of a method.
        """
        for ref in self.functions:
            manager_id, param, name = ref.split(".", 2)
            if manager_id == manager.id and "." in name:
                self.error(
                    f"'{name}' can't have a '.' in its name",
                    f"managers ({manager.id}).{param}.{name}",
                )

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
        option_params = self.registry.terrain_layout.params
        self.check_args(terrain.options, option_params, False, "scene.terrain.options")
        lengths = [len(row) for row in terrain.grid]
        is_uneven = len(set(lengths)) > 1 or 0 in lengths
        if is_uneven:
            self.error(
                "every row needs the same number of subterrains, and at least one, got "
                f"rows of {lengths}",
                "scene.terrain.grid",
            )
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
            # Nothing decodes a tagged value here, and exported code would write its text as code
            has_tag = contains_tag(value)
            if has_tag:
                self.error(
                    "this has to be a plain value, without a '$' tag like '$ref'",
                    f"{where}.{name}",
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
        if accepts_extra:
            for name in set(args) - set(params):
                self.check_value(args[name], None, f"{where}.{name}")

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
            self.check_ref_args(value, where)
        elif tag == "$fn":
            self.check_fn(value, where)
        elif tag == "$obj":
            self.check_obj(value, where)
        elif tag == "$tensor":
            self.check_tensor(value["$tensor"], where)
        elif tag == "$code":
            self.check_code(value["$code"], where)
        elif isinstance(value, dict):
            self.check_dict(value, annotation, where)
        elif isinstance(value, list):
            hint_at = sequence_item_hint(annotation)
            for i, item in enumerate(value):
                self.check_value(item, hint_at(i), f"{where}[{i}]")

    def check_fn(self, value: dict[str, Any], where: str) -> None:
        try:
            info = self.registry.function(value["$fn"])
        except SpecError as error:
            name = str(value["$fn"])
            is_condition = name in self.conditions
            message = f"'{name}' is a manager's condition; use '$ref' instead of '$fn'"
            self.error(message if is_condition else str(error), where)
            return
        args = value.get("args") or {}
        is_args = isinstance(args, dict)
        params = info.params
        if is_args:
            params = typed_params(info, args, self.functions, self.registry)
        self.check_args(
            args,
            params,
            False,
            f"{where}.args",
            group_param="entity" if info.category in EVENT_CATEGORIES else None,
        )
        if is_args:
            for problem, param in self.curriculum.function_problems(info, args):
                self.error(problem, f"{where}.args.{param}")

    def check_obj(self, value: dict[str, Any], where: str) -> None:
        try:
            info = self.registry.value(value["$obj"])
        except SpecError as error:
            self.error(str(error), where)
            return
        self.check_args(value.get("args") or {}, info.params, False, f"{where}.args")

    def check_tensor(self, data: Any, where: str) -> None:
        is_numbers = self._is_numbers(data)
        if not is_numbers:
            self.error(
                "'$tensor' must be a number or a (nested) list of numbers", where
            )

    def check_code(self, path: Any, where: str) -> None:
        is_code_path = isinstance(path, str) and CODE_PATH.fullmatch(path)
        if not is_code_path:
            self.error(
                f"'$code' must be an import path like 'my_pkg.module:name', got {path!r}",
                where,
            )

    def check_dict(self, value: dict[str, Any], annotation: Any, where: str) -> None:
        needs_function = takes_function_config(annotation)
        if needs_function and "fn" not in value:
            self.error("'fn' is required", where)
        hint_for = item_hints(annotation)
        has_int_keys = takes_int_keys(annotation)
        for key, item in value.items():
            is_whole_number = str(key).isdecimal()
            if has_int_keys and not is_whole_number:
                self.error(f"'{key}' must be a whole number of 0 or more", where)
            self.check_value(item, hint_for(key), f"{where}.{key}")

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
            expected = "expected " + " or ".join(sorted(allowed_kinds))
            if target in self.conditions:
                expected = (
                    "it has an answer for each environment, so it only works as the 'when' "
                    "of a reward or termination"
                )
            self.error(f"'{target}' can't be used here: {expected}", where)

        function, _ = split_method(target, self.functions)
        if function in self.functions:
            self._check_runs_once(function, where)

        object_count = self.groups.get(target, 1)
        takes_one = annotation is not None and not takes_list(annotation)
        if object_count > 1 and takes_one and not can_be_group:
            self.error(
                f"'{target}' is {object_count} objects, and this takes one. Only an event's "
                "entity can be a group, which runs the event once for each object.",
                where,
            )

    def check_ref_args(self, value: dict[str, Any], where: str) -> None:
        """Check the ``args`` of a ``$ref``. Only a manager's condition takes them."""
        condition = self.conditions.get(value["$ref"])
        if condition is not None:
            args = value.get("args") or {}
            self.check_args(args, condition.params, False, f"{where}.args")
        elif "args" in value:
            self.error(f"a '$ref' to '{value['$ref']}' takes no 'args'", where)

    def _check_runs_once(self, function: str, where: str) -> None:
        """Check that a function a ``$ref`` points to isn't copied for a group of objects."""
        group = fanned_out({"fn": self.functions[function]}, self.groups)
        if group is not None:
            self.error(
                f"'{function}' runs once for each object in '{group}', so there's more than "
                "one of it to refer to",
                where,
            )

    def check_curriculum(self, cfg: Any, where: str) -> None:
        if not isinstance(cfg, dict):
            return
        for name, item in cfg.items():
            problems = (
                self.curriculum.item_problems(item) if isinstance(item, dict) else ()
            )
            for problem in problems:
                self.error(problem, f"{where}.{name}.cooldown_iterations")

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
            if mode == "on_startup":
                for problem in self.curriculum.startup_problems(fn):
                    self.error(problem, f"{where}.{name}")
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
