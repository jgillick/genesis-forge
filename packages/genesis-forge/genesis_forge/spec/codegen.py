"""
Turning a spec into a project of plain Python, the same as an example's.

The code written doesn't read the spec, or import :mod:`genesis_forge.spec` at all: it builds
the scene and managers directly, the way you would write it by hand. Use it when you need
something JSON can't describe. After exporting, you edit the code.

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
    sequence_item_hint,
    split_code_path,
    tag_of,
    takes_list,
    validate,
    wants_float,
    wants_tuple,
)
from .registry import (
    GENESIS_OPTIONS,
    Registry,
    option_enum,
)
from .schema import OBJECT_SHAPES, ObjectSpec, SensorSpec, Spec, SpecError

# ruff's line length, which the code written is laid out for
LINE_LENGTH = 88
# Statements in __init__ and config() sit two levels in: in the class, then the method
BODY_INDENT = 8

# What ManagedEnvironment and GenesisEnv set on themselves, which a manager or sensor attribute
# can't be named, on top of their methods and properties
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
        spec_dir: The spec's folder. A robot file the spec gives relative to it is rewritten
                  relative to ``out_dir``, since training runs in the project's folder.
        out_dir: Where the project will be written.
        registry: The catalog for the spec's imports, if it's been read already.

    Raises:
        SpecError: If the spec has problems, which code made from it would have too.
    """
    registry = registry or Registry(spec.imports)
    errors = validate(spec, registry)
    if errors:
        raise SpecError(
            "the spec has problems:\n" + "\n".join(f"  - {e}" for e in errors)
        )
    writer = _EnvironmentWriter(spec, registry, spec_dir, out_dir)
    environment = writer.write()
    return {
        "environment.py": environment,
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
    Write the project for ``spec`` to ``out_dir``, with the modules of your own beside the spec
    that it imports.

    Args:
        spec: The spec.
        spec_path: The spec's file, which its own modules and relative robot file are next to.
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
    files: dict[Path, str | Path] = {
        out_dir / name: text
        for name, text in project_files(spec, spec_dir, out_dir, registry).items()
    }
    for source in _own_files(spec, spec_dir):
        if (out_dir / source.name) in files:
            raise SpecError(
                f"your module {source.name} has the name of a file the project writes; "
                "rename it",
                "imports",
            )
        if source.resolve() != out_dir / source.name:
            files[out_dir / source.name] = source

    existing = sorted(str(path) for path in files if path.exists())
    if existing and not overwrite:
        raise FileExistsError(f"already there: {', '.join(existing)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in files.items():
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        elif content.is_dir():
            shutil.copytree(
                content,
                path,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        else:
            shutil.copyfile(content, path)
    return list(files)


def class_name(spec_name: str) -> str:
    """The environment class's name, like ``Go2BasicEnv`` for a spec named ``go2-basic``."""
    words = re.findall(r"[A-Za-z0-9]+", spec_name)
    name = "".join(w[:1].upper() + w[1:] for w in words)
    if not name or name[0].isdigit():
        name = f"Spec{name}"
    return name if name.endswith("Env") else f"{name}Env"


def _own_modules(spec: Spec) -> set[str]:
    """The top-level names of the modules the spec imports, which may be ones of your own."""
    modules = {path.split(".")[0] for path in spec.imports}

    def walk(value: Any) -> None:
        if tag_of(value) == "$code":
            modules.add(split_code_path(value["$code"])[0].split(".")[0])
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
    The modules and packages beside the spec that it needs: the ones it imports by name, and
    the ones those import in turn.
    """
    found: dict[str, Path] = {}
    to_find = _own_modules(spec)
    while to_find:
        module = to_find.pop()
        if module in found:
            continue
        for path in (spec_dir / f"{module}.py", spec_dir / module):
            if path.exists():
                found[module] = path
                to_find |= _imported_modules(path)
    return [found[module] for module in sorted(found)]


def _imported_modules(path: Path) -> set[str]:
    """The top-level names of the modules that a module, or a package's modules, import."""
    modules: set[str] = set()
    sources = path.rglob("*.py") if path.is_dir() else [path]
    for source in sources:
        for node in ast.walk(ast.parse(source.read_bytes())):
            if isinstance(node, ast.Import):
                modules |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules.add(node.module.split(".")[0])
    return modules


class _EnvironmentWriter:
    """
    Writes ``environment.py``: a ManagedEnvironment that builds what the spec describes.

    The code is laid out the way ruff formats it, so each value is written knowing where it
    goes: the ``indent`` of the line it starts on, and the ``column`` it starts at on that
    line. ``_wrap`` uses them to put it on one line when it fits, or else one item a line.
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
        #: Each name imported with ``from <module> import <name>``, by the name it's used as
        self.imported: dict[str, tuple[str, str]] = {}
        #: The variables of the loops over groups of objects
        self.loop_names: set[str] = set()
        self.uses_torch = False

        taken = set(dir(ManagedEnvironment)) | ENV_ATTRIBUTES
        #: What a ``$ref`` is written as, by its target
        self.refs: dict[str, str] = {
            "robot": "self.robot",
            "terrain": "self.terrain",
            "terrain_layout": "self.terrain_layout",
        }
        for name in spec.scene.sensors:
            attr = self._free_name(name, "sensor", taken)
            taken.add(attr)
            self.refs[f"sensors.{name}"] = f"self.{attr}"
        #: How many objects each group's ``$ref`` is
        self.groups = object_groups(spec)
        for name in spec.scene.objects:
            attr = self._free_name(name, "objects", taken)
            taken.add(attr)
            self.refs[f"objects.{name}"] = f"self.{attr}"
        for manager in spec.managers:
            attr = self._free_name(manager.id, "manager", taken)
            taken.add(attr)
            self.refs[manager.id] = f"self.{attr}"

    def write(self) -> str:
        # The methods first: writing them is what records what they import, and whether
        # they need torch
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
        """``__init__``'s body: the env's settings, then the scene and what's in it."""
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
        arg_indent = BODY_INDENT + 4
        options = [("show_viewer", "not headless")]
        # The sim options always have the env's dt, which Genesis has to step by
        for key, values in (("sim", {"dt": None, **scene.sim}), ("rigid", scene.rigid)):
            if not values:
                continue
            arg = f"{key}_options"
            options_class = GENESIS_OPTIONS[key][0]
            column = _after(f"{arg}=", arg_indent)
            options.append(
                (arg, self._genesis_options(options_class, values, arg_indent, column))
            )
        options.append(("vis_options", "gs.options.VisOptions(rendered_envs_idx=[0])"))
        return self._assign(
            "self.scene",
            lambda column: self._call("gs.Scene", options, BODY_INDENT, column),
        )

    def _genesis_options(
        self, options_class: str, values: dict[str, Any], indent: int, column: int
    ) -> str:
        """
        A ``gs.options`` class, with JSON's names for Genesis's enums, like ``"Newton"``,
        written as the enum member, like ``gs.constraint_solver.Newton``.
        """
        cls = getattr(gs.options, options_class)
        args = []
        for name, value in values.items():
            if name == "dt":
                args.append(("dt", "self.dt"))
                continue
            enum_cls = option_enum(cls, name)
            if enum_cls is not None and isinstance(value, str):
                gs_name = next((n for n, v in vars(gs).items() if v is enum_cls), None)
                if gs_name is None:
                    raise SpecError(
                        f"no gs.<name> for {enum_cls.__name__}, to write {value!r} with",
                        f"scene.{name}",
                    )
                args.append((name, f"gs.{gs_name}.{value}"))
            else:
                args.append(self._arg(name, value, None, indent))
        return self._call(f"gs.options.{options_class}", args, indent, column)

    def _terrain(self) -> list[str]:
        terrain = self.spec.scene.terrain
        if terrain.type != "layout":
            return ["self.terrain = self.scene.add_entity(gs.morphs.Plane())"]

        # TerrainLayout(grid=[[Flat(), ...], ...]): each level of brackets one level in
        grid_indent = BODY_INDENT + 4
        row_indent = grid_indent + 4
        cell_indent = row_indent + 4

        def cell_call(cell: dict[str, Any]) -> str:
            name = self._import("genesis_forge.terrain", cell["type"])
            args = {k: v for k, v in cell.items() if k != "type"}
            params = self.registry.subterrain(cell["type"]).params
            return self._class_call(name, args, params, cell_indent, cell_indent)

        rows = [
            _wrap("[", [cell_call(cell) for cell in row], "]", row_indent, row_indent)
            for row in terrain.grid
        ]
        layout = self._import("genesis_forge.terrain", "TerrainLayout")
        args = [
            (None, "self.scene"),
            ("grid", _wrap("[", rows, "]", grid_indent, _after("grid=", grid_indent))),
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

    def _robot(self) -> str:
        robot = self.spec.scene.robot
        # The morph is add_entity's argument, one level in
        indent = BODY_INDENT + 4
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
        A group of objects: a list of them, each one further along the row they start in,
        or the object itself for a group of one.
        """
        many = obj.count > 1
        # The morph is add_entity's argument, one level in, and one more inside the list
        indent = BODY_INDENT + (8 if many else 4)
        args = [(key, _literal(getattr(obj, key))) for key in OBJECT_SHAPES[obj.shape]]
        x, y, z = obj.start(0)
        pos = f"({_literal(x)} + i * {_literal(obj.spacing)}, {_literal(y)}, {_literal(z)})"
        args.append(("pos", pos if many else _literal(obj.start(0))))
        if obj.fixed:
            args.append(("fixed", "True"))
        items = [self._call(f"gs.morphs.{obj.shape}", args, indent, indent)]
        if obj.colors:
            colors = [_literal(tuple(c)) for c in obj.colors]
            color_indent = indent + 4
            column = _after("color=", color_indent)
            if many and len(colors) > 1:
                pick = f"[i % {len(colors)}]"
                # The index goes after the list's closing bracket, so it counts toward its line
                color = _wrap("[", colors, "]", color_indent, column + len(pick)) + pick
            else:
                color = colors[0]
            rough = self._call(
                "gs.surfaces.Rough",
                [("color", color)],
                indent,
                _after("surface=", indent),
            )
            items.append(f"surface={rough}")
        target = self.refs[f"objects.{name}"]
        if not many:
            return self._assign(
                target,
                lambda column: _wrap(
                    "self.scene.add_entity(", items, ")", BODY_INDENT, column
                ),
            )
        add = _wrap(
            "self.scene.add_entity(", items, ")", BODY_INDENT + 4, BODY_INDENT + 4
        )
        pad = " " * (BODY_INDENT + 4)
        return (
            f"{target} = [\n{pad}{add}\n{pad}for i in range({obj.count})\n"
            f"{' ' * BODY_INDENT}]"
        )

    def _one_each(
        self, key: str, item: Any, annotation: Any, group: str, indent: int, column: int
    ) -> str:
        """
        An event given a group as its entity, as a dict comprehension running it once for
        each object, named ``<event>_<i>`` as the spec environment names them.
        """
        ref = self.refs[group]
        name = ref.removeprefix("self.")
        each = self._loop_name(name)
        key_source = (
            'f"'
            + json.dumps(key)[1:-1].replace("{", "{{").replace("}", "}}")
            + '_{i}": '
        )
        loop = f"for i, {each} in enumerate({ref})"
        # The event's entity is the one object of this turn of the loop
        self.refs[group] = each
        try:
            inline = self._value(item, annotation, indent, column + 3 + len(key_source))
            if "\n" not in inline:
                line = f"**{{{key_source}{inline} {loop}}}"
                if column + len(line) + 1 <= LINE_LENGTH:
                    return line
            inner = indent + 4
            value = self._value(item, annotation, inner, _after(key_source, inner))
        finally:
            self.refs[group] = ref
        pad = " " * inner
        return f"**{{\n{pad}{key_source}{value}\n{pad}{loop}\n{' ' * indent}}}"

    def _loop_name(self, group: str) -> str:
        """The variable for one object of a group: ``block`` for ``blocks``, if that's free."""
        singular = group.removesuffix("s")
        usable = singular.isidentifier() and not keyword.iskeyword(singular)
        # The loop's index is i
        taken = singular in {group, "i", "gs", "torch", *self.imported}
        name = singular if usable and not taken else f"{group}_entity"
        # What's imported from here on can't take the name
        self.loop_names.add(name)
        return name

    def _robot_file(self, file: str) -> str:
        """
        The robot's file, relative to the project when the spec gives it relative to its own
        folder. Otherwise it's absolute, or one of Genesis's own, which Genesis finds by name.
        """
        if (
            self.spec_dir is None
            or self.out_dir is None
            or Path(file).is_absolute()
            or not (self.spec_dir / file).exists()
        ):
            return file
        return os.path.relpath(self.spec_dir / file, self.out_dir)

    def _sensors(self) -> list[str]:
        sensors = self.spec.scene.sensors
        lines = []
        if any(sensor.site is not None for sensor in sensors.values()):
            mjcf_sites = self._import("genesis_forge.mjcf", "mjcf_sites")
            lines.append(f"sites = {mjcf_sites}(self.robot)")
        return lines + [
            self._add_sensor(name, sensor) for name, sensor in sensors.items()
        ]

    def _add_sensor(self, name: str, sensor: SensorSpec) -> str:
        # The sensor's options are add_sensor's argument, one level in
        options = self._sensor(sensor, BODY_INDENT + 4)
        return self._assign(
            self.refs[f"sensors.{name}"],
            lambda column: _wrap(
                "self.scene.add_sensor(", [options], ")", BODY_INDENT, column
            ),
        )

    def _sensor(self, sensor: SensorSpec, indent: int) -> str:
        """A ``gs.sensors`` options class, on a line indented by ``indent``."""
        args: list[tuple[str | None, str]]
        if sensor.site is not None:
            # The site is the sensor's entity, link and offsets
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
        arg_indent = indent + 4
        for name, value in sensor.options.items():
            # A ray caster's pattern is a class of its own, which the spec names by "type"
            if name == "pattern" and isinstance(value, dict):
                pattern = dict(value)
                pattern_class = f"gs.sensors.{pattern.pop('type')}"
                pattern_args = [
                    self._arg(k, v, None, arg_indent) for k, v in pattern.items()
                ]
                column = _after(f"{name}=", arg_indent)
                args.append(
                    (name, self._call(pattern_class, pattern_args, arg_indent, column))
                )
            else:
                args.append(self._arg(name, value, None, indent))
        return self._call(f"gs.sensors.{sensor.type}", args, indent, indent)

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
        """Import a manager class: by its name, if it's built in, or else by its full path."""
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
        params: dict,
        indent: int,
        column: int,
        first: str | None = None,
    ) -> str:
        """
        A call of a class with the spec's arguments for it, typed by its ``params``, and
        ``first`` before them, like a manager's ``self``.
        """
        items = [(None, first)] if first else []
        for arg, value in args.items():
            annotation = params[arg].annotation if arg in params else None
            items.append(self._arg(arg, value, annotation, indent))
        return self._call(name, items, indent, column)

    def _arg(
        self, name: str, value: Any, annotation: Any, indent: int
    ) -> tuple[str, str]:
        """
        A keyword argument with a value from the spec, for a call on a line indented by
        ``indent``. If the call is split, the argument goes on a line one level in.
        """
        arg_indent = indent + 4
        return name, self._value(
            value, annotation, arg_indent, _after(f"{name}=", arg_indent)
        )

    def _value(self, value: Any, annotation: Any, indent: int, column: int) -> str:
        """
        A JSON value as Python source, shaped by the parameter's type the same way the
        Resolver shapes it, so the code builds what the spec does. ``indent`` and ``column``
        are as ``_wrap`` takes them.
        """
        tag = tag_of(value)
        if tag == "$ref":
            target = value["$ref"]
            # A group of one is written as the object, so it's a list only where one's taken,
            # as the Resolver gives it
            if self.groups.get(target) == 1 and (
                annotation is None or takes_list(annotation)
            ):
                return f"[{self.refs[target]}]"
            return self.refs[target]
        if tag == "$fn":
            info = self.registry.function(value["$fn"])
            prefix, _, short = value["$fn"].rpartition(".")
            # Built-in functions are written by their module, like rewards.base_height, as
            # the examples have them; your own are imported by name
            if info.cls.__module__.startswith("genesis_forge.mdp"):
                module = self._import("genesis_forge.mdp", prefix)
                name = f"{module}.{short}"
            else:
                name = self._import(prefix, short)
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
            if value.get("per_env"):
                dims = self._depth(data)
                tensor += f".repeat(self.num_envs{', 1' * dims})"
            return tensor
        if tag == "$code":
            return self._import(*split_code_path(value["$code"]))
        if isinstance(value, dict):
            hints = item_hints(annotation)
            items = []
            item_indent = indent + 4
            for key, item in value.items():
                group = fanned_out(item, self.groups)
                if group:
                    items.append(
                        self._one_each(
                            key, item, hints(key), group, item_indent, item_indent
                        )
                    )
                    continue
                key_source = f"{_literal(key)}: "
                column_after = _after(key_source, item_indent)
                items.append(
                    key_source
                    + self._value(item, hints(key), item_indent, column_after)
                )
            return _wrap("{", items, "}", indent, column)
        if isinstance(value, list):
            item_hint = sequence_item_hint(annotation)
            items = [
                self._value(item, item_hint(i), indent + 4, indent + 4)
                for i, item in enumerate(value)
            ]
            if wants_tuple(annotation):
                return _wrap("(", items, ")", indent, column, one_tuple=True)
            return _wrap("[", items, "]", indent, column)
        if type(value) is int and wants_float(annotation):
            return repr(float(value))
        return _literal(value)

    """
    Imports
    """

    def _import(self, module: str, name: str) -> str:
        """
        Import ``name`` from ``module``, and return what to call it here: its own name, unless
        that's taken by something else imported, when it's imported as another.
        """
        for local, source in self.imported.items():
            if source == (module, name):
                return local
        local = name
        n = 2
        taken = {"gs", "torch", self.class_name, *self.imported, *self.loop_names}
        while local in taken:
            local = f"{name}_{n}"
            n += 1
        self.imported[local] = (module, name)
        return local

    def _import_lines(self) -> list[str]:
        by_module: dict[str, list[str]] = {}
        for local, (module, name) in self.imported.items():
            by_module.setdefault(module, []).append(
                name if local == name else f"{name} as {local}"
            )
        # Genesis Forge's, then a block of the rest, which are mostly your own
        lines = []
        modules = sorted(
            by_module, key=lambda m: (not m.startswith("genesis_forge"), m)
        )
        for i, module in enumerate(modules):
            first_of_the_rest = (
                i > 0
                and not module.startswith("genesis_forge")
                and modules[i - 1].startswith("genesis_forge")
            )
            if first_of_the_rest:
                lines.append("")
            names = sorted(by_module[module], key=str.lower)
            line = f"from {module} import {', '.join(names)}"
            if len(line) <= LINE_LENGTH:
                lines.append(line)
            else:
                lines += [f"from {module} import (", *[f"    {n}," for n in names], ")"]
        return lines

    """
    Layout
    """

    @staticmethod
    def _call(
        name: str, args: list[tuple[str | None, str]], indent: int, column: int
    ) -> str:
        """A call. Each argument is ``(name, value)``, or ``(None, value)`` if positional."""
        items = [value if key is None else f"{key}={value}" for key, value in args]
        return _wrap(f"{name}(", items, ")", indent, column)

    @staticmethod
    def _assign(target: str, render: Callable[[int], str]) -> str:
        """
        ``target = value``, as a statement of a method's body, where ``render(column)`` writes
        the value for the column it starts at.
        """
        prefix = f"{target} = "
        return prefix + render(_after(prefix, BODY_INDENT))

    @staticmethod
    def _indent(statements: list[str], indent: int) -> list[str]:
        """
        Statements indented into a block. Only their first lines: a statement's continuation
        lines are laid out with their whole indent already.
        """
        pad = " " * indent
        return [f"{pad}{statement}" if statement else "" for statement in statements]

    """
    Naming
    """

    @staticmethod
    def _free_name(name: str, suffix: str, taken: set[str]) -> str:
        """``name``, as an attribute of the env, or ``name_<suffix>`` if the env has one already."""
        usable = name.isidentifier() and not keyword.iskeyword(name)
        if usable and name not in taken:
            return name
        base = re.sub(r"\W", "_", name)
        if not base[:1].isidentifier():
            base = f"_{base}"
        candidate = f"{base}_{suffix}"
        n = 2
        while candidate in taken:
            candidate = f"{base}_{suffix}{n}"
            n += 1
        return candidate

    @staticmethod
    def _public_module(cls: type) -> str:
        """The shortest module ``cls`` can be imported from, like ``genesis_forge.managers``."""
        parts = cls.__module__.split(".")
        for end in range(1, len(parts) + 1):
            module = ".".join(parts[:end])
            try:
                if getattr(importlib.import_module(module), cls.__name__, None) is cls:
                    return module
            except ImportError:
                continue
        return cls.__module__

    @classmethod
    def _depth(cls, data: Any) -> int:
        """How many lists deep ``data`` is nested."""
        return 1 + cls._depth(data[0]) if isinstance(data, list) and data else 0


def _wrap(
    open_: str,
    items: list[str],
    close: str,
    indent: int,
    column: int,
    one_tuple: bool = False,
) -> str:
    """
    Items in brackets: on one line if they fit, or else one a line, the way ruff formats them.

    Args:
        indent: The indent of the line the brackets open on. Split, the items go on lines
                one level in, and the closing bracket on a line of its own at ``indent``.
        column: Where on that line the brackets open, to tell whether they fit.
        one_tuple: Whether it's a tuple, which needs a comma after a single item.
    """
    trailing = "," if one_tuple and len(items) == 1 else ""
    inline = f"{open_}{', '.join(items)}{trailing}{close}"
    if "\n" not in inline and column + len(inline) + 1 <= LINE_LENGTH:
        return inline
    if not items:
        return f"{open_}{close}"
    pad = " " * (indent + 4)
    body = "".join(f"{pad}{item},\n" for item in items)
    return f"{open_}\n{body}{' ' * indent}{close}"


def _after(prefix: str, indent: int) -> int:
    """The column a value starts at, after ``prefix`` on a line indented by ``indent``."""
    return indent + len(prefix)


def _docstring_text(text: str) -> str:
    """Text for inside a docstring, so a quote or backslash in it can't end or escape it."""
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _literal(value: Any) -> str:
    """A plain JSON value as Python, on one line, with strings in double quotes as ruff has them."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, tuple):
        inner = ", ".join(_literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, dict):
        items = (f"{_literal(k)}: {_literal(v)}" for k, v in value.items())
        return "{" + ", ".join(items) + "}"
    return repr(value)


"""
The other files
"""


def _template(name: str) -> Template:
    """One of the files in ``templates/``, which the project's files besides environment.py are made from."""
    return Template(
        resources.files(__package__).joinpath("templates", name).read_text()
    )


def _slug(spec_name: str) -> str:
    """
    A spec's name as the project's name and its log folder's.

    train.py deletes its log folder each time it starts, so a name like ".." or an empty one
    must never be used as it is.
    """
    return re.sub(r"[^a-z0-9]+", "-", spec_name.lower()).strip("-") or "experiment"


def _train_py(spec: Spec, env_class: str) -> str:
    training = spec.training
    cfg = _wrap_json(training.cfg, 0, len("TRAINING_CFG = "))
    video = ""
    if training.video is not None and spec.scene.camera is not None:
        video = _template("video.py.tmpl").substitute(
            every=training.video.every_n_iterations,
            length=_literal(training.video.length_sec),
            # rsl_rl's runner reads this from the config. Use 24 if the spec doesn't set it.
            steps=training.cfg.get("num_steps_per_env", 24),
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
    slug = _slug(spec.name)
    text = _template("pyproject.toml.tmpl").substitute(
        name=slug,
        # A JSON string is a TOML basic string too, with its quotes and backslashes escaped
        description=json.dumps(
            f"Trains {spec.name}, written from its Genesis Forge spec.",
            # TOML refuses the \ud83e\udd16 pairs JSON escapes an emoji as
            ensure_ascii=False,
        ),
        version=importlib.metadata.version("genesis-forge"),
    )
    # Run from a checkout, as the studio is, use the checkout's genesis-forge, the same as
    # the examples do, since the code may use what's not released yet. Relative when the
    # project is in the checkout too, so the two can move together.
    package_dir = Path(genesis_forge.__file__).resolve().parents[1]
    if out_dir is not None and (package_dir / "pyproject.toml").exists():
        checkout = package_dir.parents[1]
        path = (
            Path(os.path.relpath(package_dir, out_dir)).as_posix()
            if out_dir.is_relative_to(checkout)
            else package_dir.as_posix()
        )
        text += f'\n[tool.uv.sources]\ngenesis-forge = {{ path = "{path}" }}\n'
    return text


def _wrap_json(value: Any, indent: int, column: int) -> str:
    """Plain JSON, like the training config, as a Python literal."""
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            key_source = f"{_literal(k)}: "
            column = _after(key_source, indent + 4)
            items.append(key_source + _wrap_json(v, indent + 4, column))
        return _wrap("{", items, "}", indent, column)
    if isinstance(value, list):
        items = [_wrap_json(v, indent + 4, indent + 4) for v in value]
        return _wrap("[", items, "]", indent, column)
    return _literal(value)
