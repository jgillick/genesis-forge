"""
Writes ``environment.py`` for a spec's project: a ManagedEnvironment in plain Python that builds
what the spec describes. :mod:`genesis_forge.spec.project` writes the project's other files.
"""

from __future__ import annotations

import importlib
import json
import keyword
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import genesis as gs

from genesis_forge import managers as manager_module
from genesis_forge.managed_env import ManagedEnvironment

from .layout import INDENT, LINE_LENGTH, after, docstring_text, fits, literal, wrap
from .refs import (
    build_plan,
    fanned_out,
    item_functions,
    manager_conditions,
    object_groups,
    split_code_path,
    split_method,
    tag_of,
    typed_params,
)
from .registry import (
    BUILTIN_FUNCTION_MODULES,
    GENESIS_OPTIONS,
    ParamInfo,
    Registry,
    option_enum,
)
from .schema import OBJECT_SHAPES, ObjectSpec, SensorSpec, Spec, SpecError, split_type
from .type_hints import (
    item_hints,
    sequence_item_hint,
    takes_int_keys,
    takes_list,
    wants_float,
    wants_tuple,
)

# The indent of a statement in __init__ or config(), which is inside a class and a method
BODY_INDENT = 2 * INDENT

# The attributes ManagedEnvironment and GenesisEnv set on themselves. The exported class can't
# use these names, or the names of their methods and properties, for its own attributes.
ENV_ATTRIBUTES = frozenset(
    {
        "scene",
        "robot",
        "terrain",
        "terrain_layout",
        "camera",
        "num_envs",
        "dt",
        "device",
        "managers",
        "episode_length",
        "step_count",
        "max_episode_length",
        "action_space",
        "observation_space",
        "extras_logging_key",
    }
)


def class_name(spec_name: str) -> str:
    """The environment class's name, like ``Go2BasicEnv`` for a spec named ``go2-basic``."""
    words = re.findall(r"[A-Za-z0-9]+", spec_name)
    name = "".join(word[:1].upper() + word[1:] for word in words)
    # A Python name can't be empty or start with a digit
    needs_prefix = not name or name[0].isdigit()
    if needs_prefix:
        name = f"Spec{name}"
    has_suffix = name.endswith("Env")
    return name if has_suffix else f"{name}Env"


class EnvironmentWriter:
    """
    Writes ``environment.py``, with a ManagedEnvironment that builds what the spec describes.

    The code is laid out the way ruff formats it. Whether a value fits on one line depends on
    where it starts, so most methods here take two numbers:

    - ``indent`` is how many spaces the line that the value starts on is indented by.
    - ``column`` is how many characters come before the value on that line, indent included.

    :func:`wrap` uses them to put the value on one line when it fits, or one item on each line
    when it doesn't.
    """

    def __init__(
        self,
        spec: Spec,
        registry: Registry,
        spec_dir: Path | None,
        out_dir: Path | None,
    ):
        self.spec = spec
        self.registry = registry
        self.spec_dir = spec_dir
        self.out_dir = out_dir
        self.class_name = class_name(spec.name)
        #: The module and name of each import, by the name the code uses for it. The two names
        #: differ for ``from <module> import <name> as <other name>``.
        self.imported: dict[str, tuple[str, str]] = {}
        #: The variables of the loops over groups of objects
        self.loop_names: set[str] = set()
        #: Whether the code needs ``import torch``
        self.uses_torch = False

        taken = set(dir(ManagedEnvironment)) | ENV_ATTRIBUTES
        #: The code for each ``$ref`` target, like ``self.robot``
        self.refs: dict[str, str] = {
            "robot": "self.robot",
            "terrain": "self.terrain",
            "terrain_layout": "self.terrain_layout",
        }
        #: How many objects each group has, by its ``$ref`` name
        self.groups = object_groups(spec)
        #: The function of each manager item, by its ``$ref`` name
        self.functions = item_functions(spec)
        #: The managers' methods that make a condition, by their ``$ref`` names
        self.conditions = manager_conditions(spec, registry)
        self.plan = build_plan(spec)
        #: The variables in config() that hold the functions a ``$ref`` points to
        self.function_names: set[str] = set()
        for name in self.plan.functions:
            self.refs[name] = self._function_variable(name)

        # Each sensor, group and manager becomes an attribute of the environment
        for name in spec.scene.sensors:
            attribute = self._free_name(name, "sensor", taken)
            taken.add(attribute)
            self.refs[f"sensors.{name}"] = f"self.{attribute}"
        for name in spec.scene.objects:
            attribute = self._free_name(name, "objects", taken)
            taken.add(attribute)
            self.refs[f"objects.{name}"] = f"self.{attribute}"
        for manager in spec.managers:
            attribute = self._free_name(manager.id, "manager", taken)
            taken.add(attribute)
            self.refs[manager.id] = f"self.{attribute}"

    def write(self) -> str:
        """The source of ``environment.py``."""
        # Write the methods before the imports, because writing them collects what to import
        init = self._init()
        config = self._config()
        lines = [
            '"""',
            f"{self.class_name}, written from the {docstring_text(self.spec.name)} spec by "
            "Genesis Forge.",
            "",
            "It doesn't read the spec: change this file, not the spec, from here on.",
            '"""',
            "",
            "import genesis as gs",
        ]
        if self.uses_torch:
            lines.append("import torch")
        lines.append("")
        lines += self._import_lines()
        lines += [
            "",
            "",
            f"class {self.class_name}(ManagedEnvironment):",
            "    def __init__(",
            "        self,",
            "        num_envs: int = 1,",
            "        headless: bool = True,",
            "        steps_per_iteration: int | None = None,",
            "    ):",
            *init,
            "",
            "    def config(self):",
            *(config or ["        pass"]),
            "",
        ]
        return "\n".join(lines)

    """
    The scene, in __init__
    """

    def _init(self) -> list[str]:
        """The body of ``__init__``, which sets up the scene and everything in it."""
        body = [self._super_init(), "", self._scene(), ""]
        body += self._terrain()
        body.append(self._robot())
        body += [
            self._objects(name, obj) for name, obj in self.spec.scene.objects.items()
        ]
        body += self._sensors()
        body += self._camera()
        body += [
            "if self.scene.viewer is not None:",
            "    self.scene.viewer.follow_entity(self.robot)",
        ]
        return self._indent(body, BODY_INDENT)

    def _super_init(self) -> str:
        self._import("genesis_forge", "ManagedEnvironment")
        env = self.spec.env
        args = [
            ("num_envs", "num_envs"),
            ("dt", literal(env.dt)),
            ("max_episode_length_sec", literal(env.max_episode_length_sec)),
            ("max_episode_random_scaling", literal(env.max_episode_random_scaling)),
            ("steps_per_iteration", "steps_per_iteration"),
        ]
        return self._call("super().__init__", args, BODY_INDENT, BODY_INDENT)

    def _scene(self) -> str:
        scene = self.spec.scene
        arg_indent = BODY_INDENT + INDENT
        args = [("show_viewer", "not headless")]
        # The simulation has to step by the env's dt. _genesis_options writes "dt" as self.dt,
        # so its value here isn't used.
        sim = {"dt": None, **scene.sim}
        for key, options in (("sim", sim), ("rigid", scene.rigid)):
            if not options:
                continue
            arg_name = f"{key}_options"
            class_name, _ = GENESIS_OPTIONS[key]
            column = after(f"{arg_name}=", arg_indent)
            source = self._genesis_options(class_name, options, arg_indent, column)
            args.append((arg_name, source))
        args.append(("vis_options", "gs.options.VisOptions(rendered_envs_idx=[0])"))
        return self._assign(
            "self.scene",
            lambda column: self._call("gs.Scene", args, BODY_INDENT, column),
        )

    def _genesis_options(
        self, class_name: str, options: dict[str, Any], indent: int, column: int
    ) -> str:
        """
        A call of a ``gs.options`` class. An enum's value is the name of its member in the
        spec, like ``"Newton"``, and is written as ``gs.constraint_solver.Newton``.
        """
        options_class = getattr(gs.options, class_name)
        args = []
        for name, value in options.items():
            if name == "dt":
                args.append(("dt", "self.dt"))
                continue
            enum_class = option_enum(options_class, name)
            if enum_class is None or not isinstance(value, str):
                args.append(self._arg(name, value, None, indent))
                continue
            gs_names = [
                gs_name
                for gs_name, gs_value in vars(gs).items()
                if gs_value is enum_class
            ]
            if not gs_names:
                raise SpecError(
                    f"no gs.<name> for {enum_class.__name__}, to write {value!r} with",
                    f"scene.{name}",
                )
            args.append((name, f"gs.{gs_names[0]}.{value}"))
        return self._call(f"gs.options.{class_name}", args, indent, column)

    def _terrain(self) -> list[str]:
        terrain = self.spec.scene.terrain
        if terrain.type != "layout":
            return ["self.terrain = self.scene.add_entity(gs.morphs.Plane())"]

        # TerrainLayout(grid=[[Flat(), ...], ...]). When the brackets are split over lines,
        # each level of them is indented further.
        grid_indent = BODY_INDENT + INDENT
        row_indent = grid_indent + INDENT
        cell_indent = row_indent + INDENT

        rows = []
        for row in terrain.grid:
            cells = [self._subterrain(cell, cell_indent) for cell in row]
            rows.append(wrap("[", cells, "]", row_indent, row_indent))
        grid = wrap("[", rows, "]", grid_indent, after("grid=", grid_indent))
        layout = self._import("genesis_forge.terrain", "TerrainLayout")
        args = [
            (None, "self.scene"),
            ("grid", grid),
            *[
                self._arg(name, value, None, BODY_INDENT)
                for name, value in terrain.options.items()
            ],
        ]
        return [
            self._assign(
                "self.terrain_layout",
                lambda column: self._call(layout, args, BODY_INDENT, column),
            ),
            "self.terrain = self.terrain_layout.entity",
        ]

    def _subterrain(self, cell: dict[str, Any], indent: int) -> str:
        """One cell of the terrain's grid, on a line of its own."""
        class_name, args = split_type(cell)
        name = self._import("genesis_forge.terrain", class_name)
        params = self.registry.subterrain(class_name).params
        return self._class_call(name, args, params, indent, indent)

    def _robot(self) -> str:
        robot = self.spec.scene.robot
        # The morph is an argument of add_entity, so it's indented one level further
        indent = BODY_INDENT + INDENT
        args = [
            ("file", literal(self._robot_file(robot.file))),
            ("pos", literal(robot.pos)),
            ("quat", literal(robot.quat)),
            *[
                self._arg(name, value, None, indent)
                for name, value in robot.options.items()
            ],
        ]
        morph = self._call(f"gs.morphs.{robot.morph}", args, indent, indent)
        return self._assign(
            "self.robot",
            lambda column: wrap(
                "self.scene.add_entity(", [morph], ")", BODY_INDENT, column
            ),
        )

    def _objects(self, name: str, obj: ObjectSpec) -> str:
        """
        Add a group of objects to the scene. A group of one is written as the object, and a
        larger group as a list comprehension over ``i``.
        """
        is_list = obj.count > 1
        # The indent of the add_entity call
        call_indent = BODY_INDENT + INDENT if is_list else BODY_INDENT
        # The indent of add_entity's arguments
        indent = call_indent + INDENT

        args = [(key, literal(getattr(obj, key))) for key in OBJECT_SHAPES[obj.shape]]
        first_pos = obj.start(0)
        pos = literal(first_pos)
        if is_list:
            x, y, z = (literal(coordinate) for coordinate in first_pos)
            pos = f"({x} + i * {literal(obj.spacing)}, {y}, {z})"
        args.append(("pos", pos))
        if obj.fixed:
            args.append(("fixed", "True"))
        items = [self._call(f"gs.morphs.{obj.shape}", args, indent, indent)]
        if obj.colors:
            items.append(self._surface(obj, indent))

        target = self.refs[f"objects.{name}"]
        if not is_list:
            return self._assign(
                target,
                lambda column: wrap(
                    "self.scene.add_entity(", items, ")", call_indent, column
                ),
            )
        add_entity = wrap(
            "self.scene.add_entity(", items, ")", call_indent, call_indent
        )
        lines = [
            f"{target} = [",
            f"{' ' * call_indent}{add_entity}",
            f"{' ' * call_indent}for i in range({obj.count})",
            f"{' ' * BODY_INDENT}]",
        ]
        return "\n".join(lines)

    def _surface(self, obj: ObjectSpec, indent: int) -> str:
        """
        The ``surface`` argument with an object's color. In a group with several colors, the
        color depends on the object's index ``i``.
        """
        colors = [literal(tuple(color)) for color in obj.colors]
        color = colors[0]
        if obj.count > 1 and len(colors) > 1:
            color_indent = indent + INDENT
            index = f"[i % {len(colors)}]"
            # The index is on the same line as the list, so leave room for it
            column = after("color=", color_indent) + len(index)
            color = wrap("[", colors, "]", color_indent, column) + index
        column = after("surface=", indent)
        rough = self._call("gs.surfaces.Rough", [("color", color)], indent, column)
        return f"surface={rough}"

    def _one_event_per_object(
        self,
        event_name: str,
        item: Any,
        annotation: Any,
        group: str,
        indent: int,
    ) -> str:
        """
        An event whose entity is a group of objects, on a line of its own. It's written as a
        dict comprehension with one event per object, unpacked into the dict of events::

            **{f"scatter_{i}": {...} for i, block in enumerate(self.blocks)}

        SpecEnvironment gives the events the same names, ``<event>_<i>``.
        """
        group_source = self.refs[group]
        loop_variable = self._loop_name(group_source.removeprefix("self."))
        loop = f"for i, {loop_variable} in enumerate({group_source})"
        # The name goes in an f-string, where a brace has to be written twice
        escaped_name = json.dumps(event_name)[1:-1]
        escaped_name = escaped_name.replace("{", "{{").replace("}", "}}")
        key = f'f"{escaped_name}_{{i}}": '

        # Inside the comprehension, a $ref to the group is the loop's object
        self.refs[group] = loop_variable
        try:
            opening = f"**{{{key}"
            value = self._value(item, annotation, indent, after(opening, indent))
            line = f"{opening}{value} {loop}}}"
            fits_on_line = "\n" not in line and fits(line, indent)
            if fits_on_line:
                return line
            inner_indent = indent + INDENT
            value = self._value(
                item, annotation, inner_indent, after(key, inner_indent)
            )
        finally:
            self.refs[group] = group_source
        lines = [
            "**{",
            f"{' ' * inner_indent}{key}{value}",
            f"{' ' * inner_indent}{loop}",
            f"{' ' * indent}}}",
        ]
        return "\n".join(lines)

    def _loop_name(self, group: str) -> str:
        """
        The loop variable for one object of a group, like ``block`` for ``blocks``. If that
        name can't be used, it's ``blocks_entity``.
        """
        singular = group.removesuffix("s")
        is_valid = singular.isidentifier() and not keyword.iskeyword(singular)
        # The loop also has an index, i
        taken = {group, "i", "gs", "torch", *self.imported, *self.function_names}
        is_taken = singular in taken
        name = singular if is_valid and not is_taken else f"{group}_entity"
        # Later imports can't use this name
        self.loop_names.add(name)
        return name

    def _robot_file(self, file: str) -> str:
        """
        The path to the robot's file. A file in the spec's folder is written relative to the
        project. Any other path stays the same: it's absolute, or a file that comes with
        Genesis, which Genesis finds by name.
        """
        if self.spec_dir is None or self.out_dir is None:
            return file
        path = self.spec_dir / file
        is_in_spec_dir = not Path(file).is_absolute() and path.exists()
        return os.path.relpath(path, self.out_dir) if is_in_spec_dir else file

    def _sensors(self) -> list[str]:
        sensors = self.spec.scene.sensors
        statements = []
        uses_sites = any(sensor.site is not None for sensor in sensors.values())
        if uses_sites:
            mjcf_sites = self._import("genesis_forge.mjcf", "mjcf_sites")
            statements.append(f"sites = {mjcf_sites}(self.robot)")
        statements += [
            self._add_sensor(name, sensor) for name, sensor in sensors.items()
        ]
        return statements

    def _add_sensor(self, name: str, sensor: SensorSpec) -> str:
        # The options are an argument of add_sensor, so they're indented one level further
        options = self._sensor(sensor, BODY_INDENT + INDENT)
        return self._assign(
            self.refs[f"sensors.{name}"],
            lambda column: wrap(
                "self.scene.add_sensor(", [options], ")", BODY_INDENT, column
            ),
        )

    def _sensor(self, sensor: SensorSpec, indent: int) -> str:
        """A sensor's ``gs.sensors`` options, on a line of their own."""
        args: list[tuple[str | None, str]]
        if sensor.site is not None:
            # The site gives the sensor its entity, link and offsets
            args = [(None, f"**sites[{literal(sensor.site)}].as_sensor_kwargs()")]
        else:
            args = [("entity_idx", "self.robot.idx")]
            if sensor.link is not None:
                link = f"self.robot.get_link({literal(sensor.link)}).idx_local"
                args.append(("link_idx_local", link))
            args += [
                ("pos_offset", literal(sensor.pos_offset)),
                ("euler_offset", literal(sensor.euler_offset)),
            ]
        for name, value in sensor.options.items():
            if name == "pattern" and isinstance(value, dict):
                args.append(("pattern", self._pattern(value, indent + INDENT)))
            else:
                args.append(self._arg(name, value, None, indent))
        return self._call(f"gs.sensors.{sensor.type}", args, indent, indent)

    def _pattern(self, pattern: dict[str, Any], indent: int) -> str:
        """A ray-casting sensor's ``pattern`` argument, from ``{"type": "<class>", ...}``."""
        class_name, options = split_type(pattern)
        args = [self._arg(name, value, None, indent) for name, value in options.items()]
        column = after("pattern=", indent)
        return self._call(f"gs.sensors.{class_name}", args, indent, column)

    def _camera(self) -> list[str]:
        camera = self.spec.scene.camera
        if camera is None:
            return []
        args = [
            ("pos", literal(camera.pos)),
            ("lookat", literal(camera.lookat)),
            ("res", literal(camera.res)),
            ("fov", literal(camera.fov)),
            ("env_idx", "0"),
            ("debug", "True"),
        ]
        statements = [
            "",
            "# The camera training videos are recorded with",
            self._assign(
                "self.camera",
                lambda column: self._call(
                    "self.scene.add_camera", args, BODY_INDENT, column
                ),
            ),
        ]
        if camera.follow_robot:
            statements.append("self.camera.follow_entity(self.robot)")
        return statements

    """
    The managers, in config()
    """

    def _config(self) -> list[str]:
        body: list[str] = []
        for name in self.plan.order:
            if body:
                body.append("")
            is_function = name in self.plan.functions
            body.append(self._function(name) if is_function else self._manager(name))
        return self._indent(body, BODY_INDENT)

    def _function(self, name: str) -> str:
        """
        A function that a ``$ref`` points to, as a variable. Its manager and whatever refers to
        it are both given the variable.
        """
        return self._assign(
            self.refs[name],
            lambda column: self._fn(self.plan.functions[name], BODY_INDENT, column),
        )

    def _manager(self, manager_id: str) -> str:
        manager = self.spec.manager(manager_id)
        info = self.registry.manager(manager.cls)
        name = self._import_class(manager.cls)
        return self._assign(
            self.refs[manager_id],
            lambda column: self._class_call(
                name,
                self.plan.manager_args[manager_id],
                info.params,
                BODY_INDENT,
                column,
                first="self",
            ),
        )

    def _import_class(self, spec_name: str) -> str:
        """
        Import a manager class. The spec has only the name of a built-in manager, and the full
        path of your own.
        """
        if spec_name in manager_module.__all__:
            return self._import("genesis_forge.managers", spec_name)
        module, _, name = spec_name.rpartition(".")
        return self._import(module, name)

    """
    Values
    """

    def _class_call(
        self,
        name: str,
        args: dict[str, Any],
        params: dict[str, ParamInfo],
        indent: int,
        column: int,
        first: str | None = None,
    ) -> str:
        """
        A call of a class with arguments from the spec.

        Args:
            name: The class's name in the code.
            args: The arguments, as the spec has them.
            params: The class's parameters, whose types shape the arguments.
            indent: The indent of the line the call starts on.
            column: Where on that line the call starts.
            first: The source of a positional argument to put first, like a manager's ``self``.
        """
        sources = [(None, first)] if first else []
        for arg_name, value in args.items():
            annotation = params[arg_name].annotation if arg_name in params else None
            sources.append(self._arg(arg_name, value, annotation, indent))
        return self._call(name, sources, indent, column)

    def _arg(
        self, name: str, value: Any, annotation: Any, indent: int
    ) -> tuple[str, str]:
        """
        The name and source of a keyword argument, for a call on a line indented by ``indent``.
        The argument is laid out for a line of its own, one level further in.
        """
        self._require_identifier(name)
        arg_indent = indent + INDENT
        column = after(f"{name}=", arg_indent)
        return name, self._value(value, annotation, arg_indent, column)

    @staticmethod
    def _require_identifier(name: str) -> None:
        """
        Refuse text from the spec that isn't a plain name. Written into the code as it is, it
        could run anything.
        """
        is_identifier = name.isidentifier()
        if not is_identifier:
            raise SpecError(f"{name!r} isn't a valid name")

    def _value(self, value: Any, annotation: Any, indent: int, column: int) -> str:
        """
        A value from the spec as Python source.

        ``annotation`` is the type of the parameter the value is for. It shapes the value the
        same way as in :meth:`Resolver.decode`, so the code builds the same environment as the
        spec does.
        """
        tag = tag_of(value)
        if tag == "$ref":
            if value["$ref"] in self.conditions:
                return self._condition(value, indent, column)
            return self._ref(value["$ref"], annotation)
        if tag == "$fn":
            return self._fn(value, indent, column)
        if tag == "$obj":
            return self._obj(value, indent, column)
        if tag == "$tensor":
            return self._tensor(value, indent, column)
        if tag == "$code":
            module_path, name = split_code_path(value["$code"])
            return self._import(module_path, name)
        if isinstance(value, dict):
            return self._dict(value, annotation, indent, column)
        if isinstance(value, list):
            return self._list(value, annotation, indent, column)
        is_whole_float = type(value) is int and wants_float(annotation)
        return repr(float(value)) if is_whole_float else literal(value)

    def _ref(self, target: str, annotation: Any) -> str:
        function, method = split_method(target, self.functions)
        if method is not None:
            self._require_identifier(method)
            return f"{self.refs[function]}.{method}"
        # The attribute for a group of one is the object itself. Put it in a list for a
        # parameter that takes a list.
        object_count = self.groups.get(target)
        wants_list = annotation is None or takes_list(annotation)
        if object_count == 1 and wants_list:
            return f"[{self.refs[target]}]"
        return self.refs[target]

    def _condition(self, value: dict[str, Any], indent: int, column: int) -> str:
        """The call of a manager's method that makes a condition."""
        target = value["$ref"]
        manager_id, _, method = target.rpartition(".")
        name = f"{self.refs[manager_id]}.{method}"
        args = value.get("args") or {}
        params = self.conditions[target].params
        return self._class_call(name, args, params, indent, column)

    def _fn(self, value: dict[str, Any], indent: int, column: int) -> str:
        info = self.registry.function(value["$fn"])
        module_path, _, function_name = value["$fn"].rpartition(".")
        # A built-in function is written with its module, like rewards.base_height, as in
        # the examples. Your own functions are imported by name.
        is_builtin = info.cls.__module__.startswith("genesis_forge.mdp")
        if is_builtin:
            module = self._import("genesis_forge.mdp", module_path)
            name = f"{module}.{function_name}"
        else:
            name = self._import(module_path, function_name)
        args = value.get("args") or {}
        params = typed_params(info, args, self.functions, self.registry)
        return self._class_call(name, args, params, indent, column)

    def _obj(self, value: dict[str, Any], indent: int, column: int) -> str:
        info = self.registry.value(value["$obj"])
        name = self._import(self._public_module(info.cls), value["$obj"])
        args = value.get("args") or {}
        return self._class_call(name, args, info.params, indent, column)

    def _tensor(self, value: dict[str, Any], indent: int, column: int) -> str:
        self.uses_torch = True
        data = value["$tensor"]
        args = [
            (None, literal(data)),
            ("device", "gs.device"),
            ("dtype", "gs.tc_float"),
        ]
        tensor = self._call("torch.tensor", args, indent, column)
        is_per_env = value.get("per_env")
        if is_per_env:
            # Repeat along a new first dimension, and leave the tensor's own as they are
            own_repeats = ", 1" * self._depth(data)
            tensor += f".repeat(self.num_envs{own_repeats})"
        return tensor

    def _dict(
        self, value: dict[str, Any], annotation: Any, indent: int, column: int
    ) -> str:
        hint_for = item_hints(annotation)
        has_int_keys = takes_int_keys(annotation)
        item_indent = indent + INDENT
        items = []
        for key, item in value.items():
            hint = hint_for(key)
            group = fanned_out(item, self.groups)
            if group:
                items.append(
                    self._one_event_per_object(key, item, hint, group, item_indent)
                )
                continue
            key_source = f"{int(key) if has_int_keys else literal(key)}: "
            item_column = after(key_source, item_indent)
            item_source = self._value(item, hint, item_indent, item_column)
            items.append(key_source + item_source)
        return wrap("{", items, "}", indent, column)

    def _list(self, value: list[Any], annotation: Any, indent: int, column: int) -> str:
        hint_at = sequence_item_hint(annotation)
        item_indent = indent + INDENT
        items = [
            self._value(item, hint_at(i), item_indent, item_indent)
            for i, item in enumerate(value)
        ]
        is_tuple = wants_tuple(annotation)
        if is_tuple:
            return wrap("(", items, ")", indent, column, is_tuple=True)
        return wrap("[", items, "]", indent, column)

    """
    Imports
    """

    def _import(self, module: str, name: str) -> str:
        """
        Import ``name`` from ``module``, and return the name to use for it in the code. If the
        name is already taken, it's imported as another one, like ``print_2``.
        """
        for local_name, source in self.imported.items():
            if source == (module, name):
                return local_name
        taken = {
            "gs",
            "torch",
            self.class_name,
            *self.imported,
            *self.loop_names,
            *self.function_names,
        }
        local_name = name
        suffix_number = 2
        while local_name in taken:
            local_name = f"{name}_{suffix_number}"
            suffix_number += 1
        self.imported[local_name] = (module, name)
        return local_name

    def _import_lines(self) -> list[str]:
        """The import lines: Genesis Forge's, then an empty line and the others."""
        names_by_module: dict[str, list[str]] = {}
        for local_name, (module, name) in self.imported.items():
            source = name if local_name == name else f"{name} as {local_name}"
            names_by_module.setdefault(module, []).append(source)

        library_lines = []
        other_lines = []
        for module in sorted(names_by_module):
            names = sorted(names_by_module[module], key=str.lower)
            is_library = module.startswith("genesis_forge")
            lines = library_lines if is_library else other_lines
            lines += self._import_statement(module, names)
        if library_lines and other_lines:
            return [*library_lines, "", *other_lines]
        return library_lines + other_lines

    @staticmethod
    def _import_statement(module: str, names: list[str]) -> list[str]:
        """The lines of one import: a single line if it fits, or else one name on each line."""
        line = f"from {module} import {', '.join(names)}"
        if len(line) <= LINE_LENGTH:
            return [line]
        name_lines = [f"{' ' * INDENT}{name}," for name in names]
        return [f"from {module} import (", *name_lines, ")"]

    """
    Layout
    """

    @staticmethod
    def _call(
        name: str, args: list[tuple[str | None, str]], indent: int, column: int
    ) -> str:
        """A call. Each argument is ``(name, source)``, or ``(None, source)`` if positional."""
        items = [
            source if arg_name is None else f"{arg_name}={source}"
            for arg_name, source in args
        ]
        return wrap(f"{name}(", items, ")", indent, column)

    @staticmethod
    def _assign(target: str, render: Callable[[int], str]) -> str:
        """
        A ``target = value`` statement in a method's body. ``render`` takes the column the value
        starts at, and returns the value's source.
        """
        prefix = f"{target} = "
        return prefix + render(after(prefix, BODY_INDENT))

    @staticmethod
    def _indent(statements: list[str], indent: int) -> list[str]:
        """
        Indent the first line of each statement. The other lines of a statement already have
        their indent.
        """
        pad = " " * indent
        return [f"{pad}{statement}" if statement else "" for statement in statements]

    """
    Naming
    """

    def _function_variable(self, name: str) -> str:
        """The variable for an item's function, named after the item, like ``air_time``."""
        item_name = name.split(".", 2)[2]
        # The modules that functions are written with, like rewards.base_height, and the other
        # names the code uses
        taken = {
            "gs",
            "torch",
            "self",
            "i",
            self.class_name,
            *BUILTIN_FUNCTION_MODULES,
            *self.function_names,
        }
        variable = self._free_name(item_name, "fn", taken)
        self.function_names.add(variable)
        return variable

    @staticmethod
    def _free_name(name: str, suffix: str, taken: set[str]) -> str:
        """
        An attribute name for something named ``name`` in the spec. If the name is taken or
        isn't valid in Python, the attribute is ``<name>_<suffix>``.
        """
        is_valid = name.isidentifier() and not keyword.iskeyword(name)
        if is_valid and name not in taken:
            return name
        base = re.sub(r"\W", "_", name)
        has_valid_start = base[:1].isidentifier()
        if not has_valid_start:
            base = f"_{base}"
        candidate = f"{base}_{suffix}"
        suffix_number = 2
        while candidate in taken:
            candidate = f"{base}_{suffix}{suffix_number}"
            suffix_number += 1
        return candidate

    @staticmethod
    def _public_module(cls: type) -> str:
        """The shortest module ``cls`` can be imported from, like ``genesis_forge.managers``."""
        parts = cls.__module__.split(".")
        for end in range(1, len(parts) + 1):
            module_path = ".".join(parts[:end])
            try:
                module = importlib.import_module(module_path)
            except ImportError:
                continue
            exported = getattr(module, cls.__name__, None)
            if exported is cls:
                return module_path
        return cls.__module__

    @classmethod
    def _depth(cls, data: Any) -> int:
        """How many lists deep ``data`` is nested, which is its tensor's number of dimensions."""
        if not isinstance(data, list) or not data:
            return 0
        return 1 + cls._depth(data[0])
