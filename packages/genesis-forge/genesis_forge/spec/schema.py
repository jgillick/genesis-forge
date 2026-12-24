"""
The environment spec: an experiment described as JSON instead of Python.

A spec holds everything ``environment.py`` and ``train.py`` would: the scene (robot, terrain,
sensors, camera), the managers and their MDP functions, and the training settings. Manager
arguments stay as plain JSON, written with the same names as the Python constructor, plus a
few tagged values for what JSON can't hold directly:

- ``{"$ref": "<id>"}``: a manager by its id, or ``robot``, ``terrain``, ``terrain_layout``,
  ``sensors.<name>``, ``objects.<name>``
- ``{"$fn": "rewards.base_height", "args": {...}}``: a constructed MDP function
- ``{"$obj": "NoisyValue", "args": {...}}``: one of the plain value classes managers take
- ``{"$tensor": [0.5, 0.0], "per_env": true}``: a constant tensor, optionally repeated per env
- ``{"$code": "my_pkg.module:name"}``: something only code can express, imported by path
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Ids a manager can't take, because a $ref to them already means something else
RESERVED_IDS = frozenset(
    {"robot", "terrain", "terrain_layout", "sensors", "camera", "objects"}
)

# The gs.morphs classes a robot can be loaded with
ROBOT_MORPHS = ("URDF", "MJCF")

# The gs.morphs shapes an object can be, and the sizes each one takes
OBJECT_SHAPES = {
    "Box": ("size",),
    "Sphere": ("radius",),
    "Cylinder": ("radius", "height"),
}


class SpecError(ValueError):
    """A spec that can't be read, or that doesn't describe a buildable environment."""

    def __init__(self, message: str, where: str = ""):
        self.message = message
        self.where = where
        super().__init__(f"{where}: {message}" if where else message)


def _require(data: dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(data, dict):
        raise SpecError(f"expected an object, got {type(data).__name__}", where)
    if key not in data:
        raise SpecError(f"'{key}' is required", where)
    return data[key]


def _object(data: Any, where: str) -> dict[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SpecError(f"expected an object, got {type(data).__name__}", where)
    return dict(data)


def _refuse_unknown(data: dict[str, Any], known: set[str], where: str) -> None:
    """Raise a SpecError for a key that means nothing here, which is usually a typo."""
    unknown = sorted(set(data) - known)
    if unknown:
        raise SpecError(
            f"unknown option(s) {unknown}, expected one of {sorted(known)}", where
        )


def _optional_name(data: dict[str, Any], key: str, where: str) -> str | None:
    name = data.get(key)
    if name is not None and not isinstance(name, str):
        raise SpecError(f"'{key}' must be a name, got {name!r}", where)
    return name


def _boolean(data: Any, where: str) -> bool:
    if not isinstance(data, bool):
        raise SpecError(f"expected true or false, got {data!r}", where)
    return data


def _positive_whole(data: Any, where: str) -> int:
    if isinstance(data, bool) or not isinstance(data, int) or data < 1:
        raise SpecError(f"expected a whole number of 1 or more, got {data!r}", where)
    return data


def _number(data: Any, kind: type[int] | type[float], where: str) -> Any:
    # A bool is an int to Python, but not a number anyone means in a spec
    if isinstance(data, bool) or not isinstance(data, (int, float)):
        raise SpecError(f"expected a number, got {data!r}", where)
    return kind(data)


def _vector(data: Any, size: int, where: str) -> tuple[float, ...]:
    if not isinstance(data, (list, tuple)) or len(data) != size:
        raise SpecError(f"expected a list of {size} numbers, got {data!r}", where)
    return tuple(_number(v, float, where) for v in data)


@dataclass
class EnvOptions:
    """The :class:`~genesis_forge.ManagedEnvironment` constructor options."""

    dt: float = 1 / 50
    max_episode_length_sec: float | None = 20
    max_episode_random_scaling: float = 0.0

    @classmethod
    def from_dict(cls, data: Any, where: str = "env") -> EnvOptions:
        data = _object(data, where)
        known = {"dt", "max_episode_length_sec", "max_episode_random_scaling"}
        _refuse_unknown(data, known, where)
        defaults = cls()
        length = data.get("max_episode_length_sec", defaults.max_episode_length_sec)
        options = cls(
            dt=_number(data.get("dt", defaults.dt), float, f"{where}.dt"),
            max_episode_length_sec=None
            if length is None
            else _number(length, float, f"{where}.max_episode_length_sec"),
            max_episode_random_scaling=_number(
                data.get(
                    "max_episode_random_scaling", defaults.max_episode_random_scaling
                ),
                float,
                f"{where}.max_episode_random_scaling",
            ),
        )
        if options.dt <= 0:
            raise SpecError(f"'dt' must be positive, got {options.dt}", where)
        return options

    def to_dict(self) -> dict[str, Any]:
        return {
            "dt": self.dt,
            "max_episode_length_sec": self.max_episode_length_sec,
            "max_episode_random_scaling": self.max_episode_random_scaling,
        }


@dataclass
class RobotSpec:
    """The robot entity, loaded from a URDF or MJCF file."""

    file: str
    morph: str = "URDF"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    #: Other ``gs.morphs.URDF`` / ``gs.morphs.MJCF`` options
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene.robot") -> RobotSpec:
        data = _object(data, where)
        _refuse_unknown(data, {"file", "morph", "pos", "quat", "options"}, where)
        morph = data.get("morph", "URDF")
        if morph not in ROBOT_MORPHS:
            raise SpecError(f"'morph' must be URDF or MJCF, got {morph!r}", where)
        return cls(
            file=str(_require(data, "file", where)),
            morph=morph,
            pos=_vector(data.get("pos", (0, 0, 0)), 3, f"{where}.pos"),
            quat=_vector(data.get("quat", (1, 0, 0, 0)), 4, f"{where}.quat"),
            options=_object(data.get("options"), f"{where}.options"),
        )

    def to_dict(self) -> dict[str, Any]:
        data = {
            "morph": self.morph,
            "file": self.file,
            "pos": list(self.pos),
            "quat": list(self.quat),
        }
        if self.options:
            data["options"] = copy.deepcopy(self.options)
        return data


@dataclass
class TerrainSpec:
    """A flat plane, or a :class:`~genesis_forge.terrain.TerrainLayout` grid of subterrains."""

    type: str = "plane"
    #: ``grid[x][y]`` of subterrains, each ``{"type": "<Subterrain class>", ...its params}``
    grid: list[list[dict[str, Any]]] = field(default_factory=list)
    #: Other ``TerrainLayout`` options, like ``subterrain_size`` or ``vertical_scale``
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene.terrain") -> TerrainSpec:
        data = _object(data, where)
        _refuse_unknown(data, {"type", "grid", "options"}, where)
        terrain_type = data.get("type", "plane")
        if terrain_type == "plane":
            return cls()
        if terrain_type != "layout":
            raise SpecError(
                f"'type' must be plane or layout, got {terrain_type!r}", where
            )
        grid = _require(data, "grid", where)
        if not isinstance(grid, list) or not grid:
            raise SpecError("'grid' must be a non-empty list", where)
        # A flat list is a single row, the same as TerrainLayout accepts
        if all(isinstance(cell, dict) for cell in grid):
            grid = [grid]
        rows = []
        for x, row in enumerate(grid):
            if not isinstance(row, list):
                raise SpecError("each grid row must be a list", f"{where}.grid[{x}]")
            for y, cell in enumerate(row):
                _require(cell, "type", f"{where}.grid[{x}][{y}]")
            rows.append([dict(cell) for cell in row])
        return cls(
            type="layout",
            grid=rows,
            options=_object(data.get("options"), f"{where}.options"),
        )

    def to_dict(self) -> dict[str, Any]:
        if self.type == "plane":
            return {"type": "plane"}
        data: dict[str, Any] = {"type": "layout", "grid": copy.deepcopy(self.grid)}
        if self.options:
            data["options"] = copy.deepcopy(self.options)
        return data


@dataclass
class SensorSpec:
    """
    A Genesis sensor (``gs.sensors.<type>``), attached to a robot link, or to a ``<site>`` of
    an MJCF robot, which gives it its link and offsets.
    """

    type: str
    link: str | None = None
    site: str | None = None
    pos_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Other sensor options. A ``pattern`` is ``{"type": "SphericalPattern", ...}``.
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        """The class name Genesis gives the built sensor, which MDP function fields are typed as."""
        return self.type if self.type.endswith("Sensor") else f"{self.type}Sensor"

    @classmethod
    def from_dict(cls, data: Any, where: str) -> SensorSpec:
        data = _object(data, where)
        known = {"type", "link", "site", "pos_offset", "euler_offset", "options"}
        _refuse_unknown(data, known, where)
        # A site is a link and offsets of its own, so a second placement would be ignored
        placed = sorted({"link", "pos_offset", "euler_offset"} & set(data))
        if data.get("site") is not None and placed:
            raise SpecError(
                f"a sensor on a site takes its placement from the site, so {placed} "
                "would be ignored",
                where,
            )
        return cls(
            type=str(_require(data, "type", where)),
            link=_optional_name(data, "link", where),
            site=_optional_name(data, "site", where),
            pos_offset=_vector(
                data.get("pos_offset", (0, 0, 0)), 3, f"{where}.pos_offset"
            ),
            euler_offset=_vector(
                data.get("euler_offset", (0, 0, 0)), 3, f"{where}.euler_offset"
            ),
            options=_object(data.get("options"), f"{where}.options"),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.type}
        if self.site is not None:
            data["site"] = self.site
        else:
            if self.link is not None:
                data["link"] = self.link
            data["pos_offset"] = list(self.pos_offset)
            data["euler_offset"] = list(self.euler_offset)
        if self.options:
            data["options"] = copy.deepcopy(self.options)
        return data


@dataclass
class ObjectSpec:
    """
    A group of identical objects added to the scene, like obstacles: ``count`` of one
    ``gs.morphs`` shape. A ``$ref`` to the group is the list of them, and an event given the
    group as its entity runs once for each.
    """

    shape: str = "Box"
    #: A Box's length, width and height, in metres
    size: tuple[float, float, float] = (0.1, 0.1, 0.1)
    #: A Sphere's or Cylinder's radius, in metres
    radius: float = 0.05
    #: A Cylinder's height, in metres
    height: float = 0.1
    count: int = 1
    #: Where the first one starts. The rest start in a row behind it, along x, until an event
    #: moves them. None starts the first a metre in front of the robot, resting on the ground.
    pos: tuple[float, float, float] | None = None
    #: Whether they're fixed in place, rather than moved by what hits them
    fixed: bool = False
    #: RGBA colors, given to the objects in turn. Empty leaves Genesis's own.
    colors: list[tuple[float, ...]] = field(default_factory=list)

    @property
    def half_height(self) -> float:
        """How far the shape reaches below its center, to rest it on the ground."""
        if self.shape == "Box":
            return self.size[2] / 2
        if self.shape == "Cylinder":
            return self.height / 2
        return self.radius

    @property
    def spacing(self) -> float:
        """How far apart the row the objects start in is: their footprint, and a gap."""
        footprint = self.size[0] if self.shape == "Box" else 2 * self.radius
        return round(footprint + 0.4, 6)

    def start(self, index: int) -> tuple[float, float, float]:
        """Where object ``index`` starts, before any event moves it."""
        x, y, z = self.pos if self.pos is not None else (1.0, 0.0, self.half_height)
        return (round(x + index * self.spacing, 6), y, z)

    @classmethod
    def from_dict(cls, data: Any, where: str) -> ObjectSpec:
        data = _object(data, where)
        shape = data.get("shape", "Box")
        if shape not in OBJECT_SHAPES:
            raise SpecError(
                f"'shape' must be one of {sorted(OBJECT_SHAPES)}, got {shape!r}", where
            )
        known = {"shape", "count", "pos", "fixed", "colors", *OBJECT_SHAPES[shape]}
        _refuse_unknown(data, known, where)
        count = _positive_whole(data.get("count", 1), f"{where}.count")
        fixed = _boolean(data.get("fixed", False), f"{where}.fixed")
        colors = data.get("colors", [])
        if not isinstance(colors, list):
            raise SpecError(f"'colors' must be a list, got {colors!r}", where)
        for i, color in enumerate(colors):
            if not isinstance(color, (list, tuple)) or len(color) not in (3, 4):
                raise SpecError(
                    f"expected 3 or 4 numbers, RGB or RGBA, got {color!r}",
                    f"{where}.colors[{i}]",
                )
        defaults = cls()
        spec = cls(
            shape=shape,
            size=_vector(data.get("size", defaults.size), 3, f"{where}.size"),
            radius=_number(
                data.get("radius", defaults.radius), float, f"{where}.radius"
            ),
            height=_number(
                data.get("height", defaults.height), float, f"{where}.height"
            ),
            count=count,
            pos=None
            if data.get("pos") is None
            else _vector(data["pos"], 3, f"{where}.pos"),
            fixed=fixed,
            colors=[
                tuple(_number(v, float, f"{where}.colors[{i}]") for v in color)
                for i, color in enumerate(colors)
            ],
        )
        for name in OBJECT_SHAPES[shape]:
            values = getattr(spec, name)
            if any(v <= 0 for v in (values if isinstance(values, tuple) else [values])):
                raise SpecError(
                    f"'{name}' must be positive, got {values}", f"{where}.{name}"
                )
        return spec

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"shape": self.shape}
        for name in OBJECT_SHAPES[self.shape]:
            value = getattr(self, name)
            data[name] = list(value) if isinstance(value, tuple) else value
        data["count"] = self.count
        if self.pos is not None:
            data["pos"] = list(self.pos)
        data["fixed"] = self.fixed
        if self.colors:
            data["colors"] = [list(c) for c in self.colors]
        return data


@dataclass
class CameraSpec:
    """The camera that records training videos."""

    pos: tuple[float, float, float] = (-2.0, -1.5, 1.75)
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    res: tuple[int, int] = (1280, 720)
    fov: float = 40
    follow_robot: bool = True

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene.camera") -> CameraSpec:
        data = _object(data, where)
        known = {"pos", "lookat", "res", "fov", "follow_robot"}
        _refuse_unknown(data, known, where)
        defaults = cls()
        width, height = _vector(data.get("res", defaults.res), 2, f"{where}.res")
        return cls(
            pos=_vector(data.get("pos", defaults.pos), 3, f"{where}.pos"),
            lookat=_vector(data.get("lookat", defaults.lookat), 3, f"{where}.lookat"),
            res=(int(width), int(height)),
            fov=_number(data.get("fov", defaults.fov), float, f"{where}.fov"),
            follow_robot=_boolean(
                data.get("follow_robot", defaults.follow_robot),
                f"{where}.follow_robot",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos": list(self.pos),
            "lookat": list(self.lookat),
            "res": list(self.res),
            "fov": self.fov,
            "follow_robot": self.follow_robot,
        }


@dataclass
class SceneSpec:
    """What goes into the ``gs.Scene`` before it's built."""

    robot: RobotSpec
    terrain: TerrainSpec = field(default_factory=TerrainSpec)
    sensors: dict[str, SensorSpec] = field(default_factory=dict)
    #: Groups of objects, like obstacles, by the name a ``$ref`` uses
    objects: dict[str, ObjectSpec] = field(default_factory=dict)
    camera: CameraSpec | None = field(default_factory=CameraSpec)
    #: ``gs.options.SimOptions`` options, besides ``dt``, which comes from the env options
    sim: dict[str, Any] = field(default_factory=lambda: {"substeps": 2})
    #: ``gs.options.RigidOptions`` options. ``constraint_solver`` is a name, like ``"Newton"``.
    rigid: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene") -> SceneSpec:
        data = _object(data, where)
        known = {"robot", "terrain", "sensors", "objects", "camera", "sim", "rigid"}
        _refuse_unknown(data, known, where)
        sensors = _object(data.get("sensors"), f"{where}.sensors")
        objects = _object(data.get("objects"), f"{where}.objects")
        for name in objects:
            # Written as an attribute in the exported code, and as objects.<name> in a $ref
            if not isinstance(name, str) or not name.isidentifier():
                raise SpecError(
                    f"an object's name must be a Python identifier, got {name!r}",
                    f"{where}.objects",
                )
        for key in ("sim", "rigid"):
            options = _object(data.get(key), f"{where}.{key}")
            if "dt" in options:
                raise SpecError(
                    f"'dt' is set in env.dt, not in the {key} options", f"{where}.{key}"
                )
        return cls(
            robot=RobotSpec.from_dict(_require(data, "robot", where), f"{where}.robot"),
            terrain=TerrainSpec.from_dict(data.get("terrain"), f"{where}.terrain"),
            sensors={
                name: SensorSpec.from_dict(sensor, f"{where}.sensors.{name}")
                for name, sensor in sensors.items()
            },
            objects={
                name: ObjectSpec.from_dict(obj, f"{where}.objects.{name}")
                for name, obj in objects.items()
            },
            # Leaving the camera out gives the default one; null turns it off
            camera=CameraSpec.from_dict(data.get("camera"), f"{where}.camera")
            if data.get("camera", {}) is not None
            else None,
            sim=_object(data.get("sim", {"substeps": 2}), f"{where}.sim"),
            rigid=_object(data.get("rigid"), f"{where}.rigid"),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "sim": copy.deepcopy(self.sim),
            "rigid": copy.deepcopy(self.rigid),
            "terrain": self.terrain.to_dict(),
            "robot": self.robot.to_dict(),
            "sensors": {
                name: sensor.to_dict() for name, sensor in self.sensors.items()
            },
            "objects": {name: obj.to_dict() for name, obj in self.objects.items()},
            "camera": self.camera.to_dict() if self.camera else None,
        }
        return data


@dataclass
class ManagerSpec:
    """One manager: its class and its constructor arguments, besides ``env``."""

    id: str
    cls: str
    args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str) -> ManagerSpec:
        data = _object(data, where)
        _refuse_unknown(data, {"id", "class", "args"}, where)
        manager_id = _require(data, "id", where)
        if not isinstance(manager_id, str) or not manager_id.isidentifier():
            raise SpecError(
                f"'id' must be a Python identifier, got {manager_id!r}", where
            )
        if manager_id in RESERVED_IDS:
            raise SpecError(
                f"'{manager_id}' is reserved and can't be a manager id", where
            )
        return cls(
            id=manager_id,
            cls=str(_require(data, "class", where)),
            args=copy.deepcopy(_object(data.get("args"), f"{where}.args")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "class": self.cls, "args": copy.deepcopy(self.args)}


@dataclass
class VideoSpec:
    """How often training videos are recorded."""

    every_n_iterations: int = 25
    length_sec: float = 10

    @classmethod
    def from_dict(cls, data: Any, where: str = "training.video") -> VideoSpec:
        data = _object(data, where)
        _refuse_unknown(data, {"every_n_iterations", "length_sec"}, where)
        defaults = cls()
        return cls(
            every_n_iterations=_positive_whole(
                data.get("every_n_iterations", defaults.every_n_iterations),
                f"{where}.every_n_iterations",
            ),
            length_sec=_number(
                data.get("length_sec", defaults.length_sec),
                float,
                f"{where}.length_sec",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "every_n_iterations": self.every_n_iterations,
            "length_sec": self.length_sec,
        }


@dataclass
class TrainingSpec:
    """The training run. ``cfg`` is the rsl_rl ``OnPolicyRunner`` config dict."""

    runner: str = "rsl_rl"
    num_envs: int = 4096
    max_iterations: int = 500
    cfg: dict[str, Any] = field(default_factory=dict)
    video: VideoSpec | None = field(default_factory=VideoSpec)

    @classmethod
    def from_dict(cls, data: Any, where: str = "training") -> TrainingSpec:
        data = _object(data, where)
        known = {"runner", "num_envs", "max_iterations", "cfg", "video"}
        _refuse_unknown(data, known, where)
        runner = data.get("runner", "rsl_rl")
        if runner != "rsl_rl":
            raise SpecError(
                f"only the rsl_rl runner is supported, got {runner!r}", where
            )
        defaults = cls()
        cfg = copy.deepcopy(_object(data.get("cfg"), f"{where}.cfg"))
        # Recording videos counts steps with it, besides rsl_rl
        if "num_steps_per_env" in cfg:
            _positive_whole(cfg["num_steps_per_env"], f"{where}.cfg.num_steps_per_env")
        return cls(
            runner=runner,
            num_envs=_positive_whole(
                data.get("num_envs", defaults.num_envs), f"{where}.num_envs"
            ),
            max_iterations=_positive_whole(
                data.get("max_iterations", defaults.max_iterations),
                f"{where}.max_iterations",
            ),
            cfg=cfg,
            video=VideoSpec.from_dict(data.get("video"), f"{where}.video")
            if data.get("video", {}) is not None
            else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "runner": self.runner,
            "num_envs": self.num_envs,
            "max_iterations": self.max_iterations,
            "cfg": copy.deepcopy(self.cfg),
            "video": self.video.to_dict() if self.video else None,
        }


@dataclass
class Spec:
    """A whole experiment: the environment and how to train it."""

    name: str
    scene: SceneSpec
    managers: list[ManagerSpec] = field(default_factory=list)
    env: EnvOptions = field(default_factory=EnvOptions)
    training: TrainingSpec = field(default_factory=TrainingSpec)
    #: Modules to import before the spec is resolved, for your own MDP functions and managers
    imports: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> Spec:
        data = _object(data, "spec")
        version = _require(data, "schema_version", "spec")
        if version != SCHEMA_VERSION:
            raise SpecError(
                f"schema_version {version} isn't supported, this version of genesis-forge "
                f"reads {SCHEMA_VERSION}",
                "spec",
            )
        known = {
            "schema_version",
            "name",
            "imports",
            "env",
            "scene",
            "managers",
            "training",
        }
        _refuse_unknown(data, known, "spec")
        raw_managers = data.get("managers", [])
        if not isinstance(raw_managers, list):
            raise SpecError("'managers' must be a list", "spec")
        managers = [
            ManagerSpec.from_dict(item, f"managers[{i}]")
            for i, item in enumerate(raw_managers)
        ]
        seen: set[str] = set()
        for i, manager in enumerate(managers):
            if manager.id in seen:
                raise SpecError(
                    f"duplicate manager id '{manager.id}'", f"managers[{i}]"
                )
            seen.add(manager.id)
        imports = data.get("imports", [])
        if not isinstance(imports, list) or not all(
            isinstance(m, str) for m in imports
        ):
            raise SpecError("'imports' must be a list of module names", "spec")
        return cls(
            name=str(_require(data, "name", "spec")),
            scene=SceneSpec.from_dict(_require(data, "scene", "spec")),
            managers=managers,
            env=EnvOptions.from_dict(data.get("env")),
            training=TrainingSpec.from_dict(data.get("training")),
            imports=list(imports),
            schema_version=version,
        )

    @classmethod
    def from_json(cls, text: str) -> Spec:
        return cls.from_dict(json.loads(text))

    @classmethod
    def from_file(cls, path: str | Path) -> Spec:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "imports": list(self.imports),
            "env": self.env.to_dict(),
            "scene": self.scene.to_dict(),
            "managers": [manager.to_dict() for manager in self.managers],
            "training": self.training.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def manager(self, manager_id: str) -> ManagerSpec:
        for manager in self.managers:
            if manager.id == manager_id:
                return manager
        raise KeyError(manager_id)
