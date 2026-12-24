"""
Writes a spec out as a project of plain Python, laid out like the ones in ``examples/``.

The project doesn't read the spec or import :mod:`genesis_forge.spec`. Its code builds the
scene and managers directly, the way you would write it by hand. Export a spec when you need
something JSON can't describe, then edit the code from there.

    from genesis_forge.spec import Spec, export

    export(Spec.from_file("specs/go2.json"), "specs/go2.json", "go2")
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import json
import keyword
import os
import re
import shutil
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from string import Template
from typing import Any

import genesis as gs

import genesis_forge
from genesis_forge import managers as manager_module
from genesis_forge.managed_env import ManagedEnvironment

from .refs import (
    fanned_out,
    item_hints,
    manager_order,
    object_groups,
    require_valid,
    sequence_item_hint,
    split_code_path,
    tag_of,
    takes_list,
    wants_float,
    wants_tuple,
)
from .registry import (
    GENESIS_OPTIONS,
    ParamInfo,
    Registry,
    option_enum,
)
from .schema import (
    DEFAULT_STEPS_PER_ENV,
    OBJECT_SHAPES,
    ObjectSpec,
    SensorSpec,
    Spec,
    SpecError,
    split_type,
)

# The exported code is laid out the way ruff formats it, with ruff's default line length
LINE_LENGTH = 88
# The spaces one level of indentation adds
INDENT = 4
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


def project_files(
    spec: Spec,
    spec_dir: Path | None = None,
    out_dir: Path | None = None,
    registry: Registry | None = None,
) -> dict[str, str]:
    """
    The files of a project that trains ``spec``, by name: ``environment.py``, ``train.py``,
    ``eval.py`` and ``pyproject.toml``.

    Args:
        spec: The spec.
        spec_dir: The spec's folder. A robot file inside it is written relative to
                  ``out_dir``, because training runs in the project's folder.
        out_dir: Where the project will be written.
        registry: The catalog for the spec's imports, if it's been read already.

    Raises:
        SpecError: If the spec has problems. Code made from it would have them too.
    """
    registry = registry or Registry(spec.imports)
    require_valid(spec, registry)
    writer = _EnvironmentWriter(spec, registry, spec_dir, out_dir)
    return {
        "environment.py": writer.write(),
        "train.py": _train_py(spec, writer.class_name),
        "eval.py": _eval_py(spec, writer.class_name),
        "pyproject.toml": _pyproject(spec, out_dir),
    }


def export(
    spec: Spec,
    spec_path: Path | str,
    out_dir: Path | str,
    overwrite: bool = False,
    registry: Registry | None = None,
) -> list[Path]:
    """
    Write the project for ``spec`` to ``out_dir``. If the spec imports modules from its own
    folder, they're copied into the project too.

    Args:
        spec: The spec.
        spec_path: The spec's file. Its folder has your own modules, and a robot file with a
                   relative path is found from there.
        out_dir: The folder to write to.
        overwrite: Whether to replace files already there.
        registry: The catalog for the spec's imports, if it's been read already.

    Returns:
        The files written.

    Raises:
        SpecError: If the spec has problems.
        FileExistsError: If a file to write is already there, and ``overwrite`` is False.
    """
    spec_dir = Path(spec_path).resolve().parent
    out_dir = Path(out_dir).resolve()
    texts = project_files(spec, spec_dir, out_dir, registry)
    # What to write to each path: text, or a file or folder to copy
    contents: dict[Path, str | Path] = {
        out_dir / name: text for name, text in texts.items()
    }
    for source in _own_files(spec, spec_dir):
        target = out_dir / source.name
        if target in contents:
            raise SpecError(
                f"your module {source.name} has the name of a file the project writes; "
                "rename it",
                "imports",
            )
        # When the project is written to the spec's own folder, the module is already there
        is_already_there = source.resolve() == target
        if not is_already_there:
            contents[target] = source

    existing = sorted(str(path) for path in contents if path.exists())
    if existing and not overwrite:
        raise FileExistsError(f"already there: {', '.join(existing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in contents.items():
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            _copy(content, path)
    return list(contents)


def _copy(source: Path, target: Path) -> None:
    """Copy a module's file, or a package's folder without its compiled files."""
    is_package = source.is_dir()
    if is_package:
        shutil.copytree(
            source,
            target,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    else:
        shutil.copyfile(source, target)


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


def _top_level_name(module_path: str) -> str:
    """The first part of a module's path, like ``my_pkg`` for ``my_pkg.rewards``."""
    return module_path.split(".")[0]


def _imported_by_spec(spec: Spec) -> set[str]:
    """
    The top-level names of the modules the spec uses, from its imports and its ``$code``
    values. Some may be installed packages, and others your own modules.
    """
    modules = {_top_level_name(path) for path in spec.imports}

    def walk(value: Any) -> None:
        tag = tag_of(value)
        if tag == "$code":
            module_path, _ = split_code_path(value["$code"])
            modules.add(_top_level_name(module_path))
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for manager in spec.managers:
        walk(manager.args)
    return modules


def _own_files(spec: Spec, spec_dir: Path) -> list[Path]:
    """
    The modules and packages in the spec's folder that the project needs. These are the ones
    the spec imports, and the ones those import in turn.
    """
    found: dict[str, Path] = {}
    to_find = _imported_by_spec(spec)
    while to_find:
        module = to_find.pop()
        if module in found:
            continue
        for path in (spec_dir / f"{module}.py", spec_dir / module):
            is_in_spec_dir = path.exists()
            if is_in_spec_dir:
                found[module] = path
                to_find |= _imported_by_file(path)
    return [found[module] for module in sorted(found)]


def _imported_by_file(path: Path) -> set[str]:
    """
    The top-level names of the modules that a Python file imports. For a package's folder, the
    imports of every file in it.
    """
    modules: set[str] = set()
    is_package = path.is_dir()
    sources = path.rglob("*.py") if is_package else [path]
    for source in sources:
        tree = ast.parse(source.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules |= {_top_level_name(alias.name) for alias in node.names}
            # A relative import, like `from . import x`, has a level above 0. It stays inside
            # the package, which is copied whole.
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(_top_level_name(node.module))
    return modules


class _EnvironmentWriter:
    """
    Writes ``environment.py``, with a ManagedEnvironment that builds what the spec describes.

    The code is laid out the way ruff formats it. Whether a value fits on one line depends on
    where it starts, so most methods here take two numbers:

    - ``indent`` is how many spaces the line that the value starts on is indented by.
    - ``column`` is how many characters come before the value on that line, indent included.

    :func:`_wrap` uses them to put the value on one line when it fits, or one item on each line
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
            f"{self.class_name}, written from the {_docstring_text(self.spec.name)} spec by "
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
            "    def __init__(self, num_envs: int = 1, headless: bool = True):",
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
            ("dt", _literal(env.dt)),
            ("max_episode_length_sec", _literal(env.max_episode_length_sec)),
            ("max_episode_random_scaling", _literal(env.max_episode_random_scaling)),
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
            column = _after(f"{arg_name}=", arg_indent)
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
            rows.append(_wrap("[", cells, "]", row_indent, row_indent))
        grid = _wrap("[", rows, "]", grid_indent, _after("grid=", grid_indent))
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
            ("file", _literal(self._robot_file(robot.file))),
            ("pos", _literal(robot.pos)),
            ("quat", _literal(robot.quat)),
            *[
                self._arg(name, value, None, indent)
                for name, value in robot.options.items()
            ],
        ]
        morph = self._call(f"gs.morphs.{robot.morph}", args, indent, indent)
        return self._assign(
            "self.robot",
            lambda column: _wrap(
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

        args = [(key, _literal(getattr(obj, key))) for key in OBJECT_SHAPES[obj.shape]]
        first_pos = obj.start(0)
        pos = _literal(first_pos)
        if is_list:
            x, y, z = (_literal(coordinate) for coordinate in first_pos)
            pos = f"({x} + i * {_literal(obj.spacing)}, {y}, {z})"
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
                lambda column: _wrap(
                    "self.scene.add_entity(", items, ")", call_indent, column
                ),
            )
        add_entity = _wrap(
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
        colors = [_literal(tuple(color)) for color in obj.colors]
        color = colors[0]
        if obj.count > 1 and len(colors) > 1:
            color_indent = indent + INDENT
            index = f"[i % {len(colors)}]"
            # The index is on the same line as the list, so leave room for it
            column = _after("color=", color_indent) + len(index)
            color = _wrap("[", colors, "]", color_indent, column) + index
        column = _after("surface=", indent)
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
            value = self._value(item, annotation, indent, _after(opening, indent))
            line = f"{opening}{value} {loop}}}"
            fits_on_line = "\n" not in line and _fits(line, indent)
            if fits_on_line:
                return line
            inner_indent = indent + INDENT
            value = self._value(
                item, annotation, inner_indent, _after(key, inner_indent)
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
        is_taken = singular in {group, "i", "gs", "torch", *self.imported}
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
            lambda column: _wrap(
                "self.scene.add_sensor(", [options], ")", BODY_INDENT, column
            ),
        )

    def _sensor(self, sensor: SensorSpec, indent: int) -> str:
        """A sensor's ``gs.sensors`` options, on a line of their own."""
        args: list[tuple[str | None, str]]
        if sensor.site is not None:
            # The site gives the sensor its entity, link and offsets
            args = [(None, f"**sites[{_literal(sensor.site)}].as_sensor_kwargs()")]
        else:
            args = [("entity_idx", "self.robot.idx")]
            if sensor.link is not None:
                link = f"self.robot.get_link({_literal(sensor.link)}).idx_local"
                args.append(("link_idx_local", link))
            args += [
                ("pos_offset", _literal(sensor.pos_offset)),
                ("euler_offset", _literal(sensor.euler_offset)),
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
        column = _after("pattern=", indent)
        return self._call(f"gs.sensors.{class_name}", args, indent, column)

    def _camera(self) -> list[str]:
        camera = self.spec.scene.camera
        if camera is None:
            return []
        args = [
            ("pos", _literal(camera.pos)),
            ("lookat", _literal(camera.lookat)),
            ("res", _literal(camera.res)),
            ("fov", _literal(camera.fov)),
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
        for manager_id in manager_order(self.spec):
            if body:
                body.append("")
            body.append(self._manager(manager_id))
        return self._indent(body, BODY_INDENT)

    def _manager(self, manager_id: str) -> str:
        manager = self.spec.manager(manager_id)
        info = self.registry.manager(manager.cls)
        name = self._import_class(manager.cls)
        return self._assign(
            self.refs[manager_id],
            lambda column: self._class_call(
                name, manager.args, info.params, BODY_INDENT, column, first="self"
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
        arg_indent = indent + INDENT
        column = _after(f"{name}=", arg_indent)
        return name, self._value(value, annotation, arg_indent, column)

    def _value(self, value: Any, annotation: Any, indent: int, column: int) -> str:
        """
        A value from the spec as Python source.

        ``annotation`` is the type of the parameter the value is for. It shapes the value the
        same way as in :meth:`Resolver.decode`, so the code builds the same environment as the
        spec does.
        """
        tag = tag_of(value)
        if tag == "$ref":
            target = value["$ref"]
            # The attribute for a group of one is the object itself. Put it in a list for a
            # parameter that takes a list.
            object_count = self.groups.get(target)
            wants_list = annotation is None or takes_list(annotation)
            if object_count == 1 and wants_list:
                return f"[{self.refs[target]}]"
            return self.refs[target]
        if tag == "$fn":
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
            return self._class_call(
                name, value.get("args") or {}, info.params, indent, column
            )
        if tag == "$obj":
            info = self.registry.value(value["$obj"])
            name = self._import(self._public_module(info.cls), value["$obj"])
            return self._class_call(
                name, value.get("args") or {}, info.params, indent, column
            )
        if tag == "$tensor":
            self.uses_torch = True
            data = value["$tensor"]
            tensor = self._call(
                "torch.tensor",
                [
                    (None, _literal(data)),
                    ("device", "gs.device"),
                    ("dtype", "gs.tc_float"),
                ],
                indent,
                column,
            )
            is_per_env = value.get("per_env")
            if is_per_env:
                # Repeat along a new first dimension, and leave the tensor's own as they are
                own_repeats = ", 1" * self._depth(data)
                tensor += f".repeat(self.num_envs{own_repeats})"
            return tensor
        if tag == "$code":
            module_path, name = split_code_path(value["$code"])
            return self._import(module_path, name)
        item_indent = indent + INDENT
        if isinstance(value, dict):
            hint_for = item_hints(annotation)
            items = []
            for key, item in value.items():
                hint = hint_for(key)
                group = fanned_out(item, self.groups)
                if group:
                    items.append(
                        self._one_event_per_object(key, item, hint, group, item_indent)
                    )
                    continue
                key_source = f"{_literal(key)}: "
                item_column = _after(key_source, item_indent)
                item_source = self._value(item, hint, item_indent, item_column)
                items.append(key_source + item_source)
            return _wrap("{", items, "}", indent, column)
        if isinstance(value, list):
            hint_at = sequence_item_hint(annotation)
            items = [
                self._value(item, hint_at(i), item_indent, item_indent)
                for i, item in enumerate(value)
            ]
            is_tuple = wants_tuple(annotation)
            if is_tuple:
                return _wrap("(", items, ")", indent, column, is_tuple=True)
            return _wrap("[", items, "]", indent, column)
        is_whole_float = type(value) is int and wants_float(annotation)
        return repr(float(value)) if is_whole_float else _literal(value)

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
        taken = {"gs", "torch", self.class_name, *self.imported, *self.loop_names}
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
        return _wrap(f"{name}(", items, ")", indent, column)

    @staticmethod
    def _assign(target: str, render: Callable[[int], str]) -> str:
        """
        A ``target = value`` statement in a method's body. ``render`` takes the column the value
        starts at, and returns the value's source.
        """
        prefix = f"{target} = "
        return prefix + render(_after(prefix, BODY_INDENT))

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


def _wrap(
    opening: str,
    items: list[str],
    closing: str,
    indent: int,
    column: int,
    is_tuple: bool = False,
) -> str:
    """
    Items in brackets, laid out the way ruff formats them. They go on one line if they fit.
    Otherwise each item goes on its own line, one level further in than ``indent``.

    Args:
        opening: The opening bracket, with any text before it, like ``"gs.Scene("``.
        items: The source of each item.
        closing: The closing bracket.
        indent: The indent of the line the brackets open on.
        column: Where on that line ``opening`` starts.
        is_tuple: Whether this is a tuple, which needs a comma after a single item.
    """
    single_item_comma = "," if is_tuple and len(items) == 1 else ""
    line = f"{opening}{', '.join(items)}{single_item_comma}{closing}"
    fits_on_line = "\n" not in line and _fits(line, column)
    if fits_on_line:
        return line
    if not items:
        return f"{opening}{closing}"
    item_indent = " " * (indent + INDENT)
    item_lines = "".join(f"{item_indent}{item},\n" for item in items)
    return f"{opening}\n{item_lines}{' ' * indent}{closing}"


def _fits(source: str, column: int) -> bool:
    """Whether source that starts at ``column`` fits on its line, with a comma after it."""
    return column + len(source) + len(",") <= LINE_LENGTH


def _after(prefix: str, indent: int) -> int:
    """The column a value starts at, after ``prefix`` on a line indented by ``indent``."""
    return indent + len(prefix)


def _docstring_text(text: str) -> str:
    """Text to put in a docstring. Its quotes and backslashes are escaped."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _literal(value: Any) -> str:
    """A plain JSON value as Python source, on one line. Strings get double quotes, like ruff's."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, tuple):
        items = ", ".join(_literal(item) for item in value)
        return f"({items},)" if len(value) == 1 else f"({items})"
    if isinstance(value, list):
        items = ", ".join(_literal(item) for item in value)
        return f"[{items}]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{_literal(key)}: {_literal(item)}" for key, item in value.items()
        )
        return f"{{{items}}}"
    return repr(value)


"""
The other files
"""


def _template(name: str) -> Template:
    """A template from ``templates/``, for one of the project's files."""
    path = resources.files(__package__).joinpath("templates", name)
    return Template(path.read_text())


def _slug(spec_name: str) -> str:
    """
    The spec's name with only lowercase letters, digits and dashes. The project and its log
    folder are named this.

    train.py deletes its log folder each time it starts. The spec's own name can't be used for
    the folder, because a name like ".." or an empty one would delete a different folder.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", spec_name.lower())
    return slug.strip("-") or "experiment"


def _train_py(spec: Spec, env_class: str) -> str:
    training = spec.training
    cfg = _wrap_json(training.cfg, 0, _after("TRAINING_CFG = ", 0))
    video = ""
    if training.video is not None and spec.scene.camera is not None:
        video = _template("video.py.tmpl").substitute(
            every=training.video.every_n_iterations,
            length=_literal(training.video.length_sec),
            steps=training.cfg.get("num_steps_per_env", DEFAULT_STEPS_PER_ENV),
        )
    return _template("train.py.tmpl").substitute(
        env_class=env_class,
        title=_docstring_text(spec.name),
        name=_literal(_slug(spec.name)),
        num_envs=training.num_envs,
        max_iterations=training.max_iterations,
        cfg=cfg,
        video=video,
        wrappers="RslRlWrapper, VideoWrapper" if video else "RslRlWrapper",
    )


def _eval_py(spec: Spec, env_class: str) -> str:
    return _template("eval.py.tmpl").substitute(
        env_class=env_class, name=_literal(_slug(spec.name))
    )


def _pyproject(spec: Spec, out_dir: Path | None) -> str:
    # JSON and TOML escape quotes and backslashes the same way, so JSON can write the string.
    # They escape emoji differently, so ensure_ascii=False leaves emoji as they are.
    description = json.dumps(
        f"Trains {spec.name}, written from its Genesis Forge spec.", ensure_ascii=False
    )
    text = _template("pyproject.toml.tmpl").substitute(
        name=_slug(spec.name),
        description=description,
        version=importlib.metadata.version("genesis-forge"),
    )
    if out_dir is None:
        return text

    # An installed genesis-forge has no pyproject.toml beside its package, but a checkout of
    # the repo does. The exported code may use changes in the checkout that aren't released
    # yet, so the project depends on the checkout's genesis-forge, like the examples do.
    package_dir = Path(genesis_forge.__file__).resolve().parents[1]
    is_checkout = (package_dir / "pyproject.toml").exists()
    if is_checkout:
        checkout_dir = package_dir.parents[1]
        # A project inside the checkout gets a relative path, so it still works if the
        # checkout moves
        is_inside_checkout = out_dir.is_relative_to(checkout_dir)
        dependency = package_dir
        if is_inside_checkout:
            dependency = Path(os.path.relpath(package_dir, out_dir))
        path = dependency.as_posix()
        text += f'\n[tool.uv.sources]\ngenesis-forge = {{ path = "{path}" }}\n'
    return text


def _wrap_json(value: Any, indent: int, column: int) -> str:
    """
    Plain JSON, like the training config, as Python source. ``indent`` and ``column`` say where
    it starts, as for :func:`_wrap`.
    """
    item_indent = indent + INDENT
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            key_source = f"{_literal(key)}: "
            item_column = _after(key_source, item_indent)
            items.append(key_source + _wrap_json(item, item_indent, item_column))
        return _wrap("{", items, "}", indent, column)
    if isinstance(value, list):
        items = [_wrap_json(item, item_indent, item_indent) for item in value]
        return _wrap("[", items, "]", indent, column)
    return _literal(value)
