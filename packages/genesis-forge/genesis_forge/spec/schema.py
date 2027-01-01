"""
The environment spec: an experiment described as JSON instead of Python.

A spec holds everything ``environment.py`` and ``train.py`` would: the scene (robot, terrain,
sensors, objects, camera), the managers and their MDP functions, and the training settings.
Manager arguments are plain JSON, with the same names as in the Python constructor. A few
tagged values stand for what JSON can't hold directly:

- ``{"$ref": "<id>"}``: a manager by its id, or ``robot``, ``terrain``, ``terrain_layout``,
  ``sensors.<name>``, ``objects.<name>``
- ``{"$ref": "velocity_command.when_stopped", "args": {...}}``: a condition for an item's
  ``when``, from a manager's method
- ``{"$fn": "rewards.base_height", "args": {...}}``: a constructed MDP function
- ``{"$obj": "NoisyValue", "args": {...}}``: one of the plain value classes managers take
- ``{"$tensor": [0.5, 0.0], "per_env": true}``: a constant tensor, optionally repeated per env
- ``{"$code": "my_pkg.module:name"}``: something only code can express, imported by path
"""

from __future__ import annotations

import copy
import json
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Ids a manager can't have, because a $ref to them already means something else
RESERVED_IDS = frozenset(
    {"robot", "terrain", "terrain_layout", "sensors", "camera", "objects"}
)

# The gs.morphs classes a robot can be loaded with
ROBOT_MORPHS = ("URDF", "MJCF")

# The gs.morphs shapes an object can be, and the size parameters of each shape
OBJECT_SHAPES = {
    "Box": ("size",),
    "Sphere": ("radius",),
    "Cylinder": ("radius", "height"),
}

# Where the first object of a group starts along x, in metres, when the spec gives no position
DEFAULT_OBJECT_X_M = 1.0

# The empty space between two objects in the row a group starts in, in metres
OBJECT_GAP_M = 0.4

# Object positions are rounded to this many decimals, to hide floating point error like
# 1.5000000000000002
POSITION_DECIMALS = 6

# How many numbers a color has: RGB or RGBA
COLOR_LENGTHS = (3, 4)

# The gs.options.SimOptions a spec gets when it sets none
DEFAULT_SIM_OPTIONS = {"substeps": 2}

# The only training library a spec can be trained with
RUNNER = "rsl_rl"

# The steps each environment takes per training iteration, when the training config doesn't
# set num_steps_per_env
DEFAULT_STEPS_PER_ENV = 24


class SpecError(ValueError):
    """A spec that can't be read, or that doesn't describe a buildable environment."""

    def __init__(self, message: str, where: str = ""):
        self.message = message
        self.where = where
        super().__init__(f"{where}: {message}" if where else message)


def split_type(data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The class name and the arguments in ``{"type": "<class>", ...its arguments}``."""
    args = dict(data)
    class_name = args.pop("type")
    return class_name, args


def _require(data: Any, key: str, where: str) -> Any:
    if not isinstance(data, dict):
        raise SpecError(f"expected an object, got {type(data).__name__}", where)
    if key not in data:
        raise SpecError(f"'{key}' is required", where)
    return data[key]


def _object(data: Any, where: str) -> dict[str, Any]:
    """A copy of a JSON object. A missing or null object is an empty one."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SpecError(f"expected an object, got {type(data).__name__}", where)
    return dict(data)


def _field_names(cls: type) -> set[str]:
    return {dataclass_field.name for dataclass_field in fields(cls)}


def _refuse_unknown(data: dict[str, Any], known: set[str], where: str) -> None:
    """Raise a SpecError if ``data`` has a key that isn't in ``known``, which is usually a typo."""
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


def _number(data: Any, where: str) -> float:
    # Python counts a bool as an int, but true and false aren't numbers in a spec
    if isinstance(data, bool) or not isinstance(data, (int, float)):
        raise SpecError(f"expected a number, got {data!r}", where)
    return float(data)


def _vector(data: Any, size: int, where: str) -> tuple[float, ...]:
    if not isinstance(data, (list, tuple)) or len(data) != size:
        raise SpecError(f"expected a list of {size} numbers, got {data!r}", where)
    return tuple(_number(item, where) for item in data)


@dataclass
class EnvOptions:
    """The :class:`~genesis_forge.ManagedEnvironment` constructor options."""

    dt: float = 1 / 50
    max_episode_length_sec: float | None = 20
    max_episode_random_scaling: float = 0.0

    @classmethod
    def from_dict(cls, data: Any, where: str = "env") -> EnvOptions:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        defaults = cls()

        dt = _number(data.get("dt", defaults.dt), f"{where}.dt")

        # A null length means episodes have no time limit
        length = data.get("max_episode_length_sec", defaults.max_episode_length_sec)
        if length is not None:
            length = _number(length, f"{where}.max_episode_length_sec")

        random_scaling = _number(
            data.get("max_episode_random_scaling", defaults.max_episode_random_scaling),
            f"{where}.max_episode_random_scaling",
        )
        if dt <= 0:
            raise SpecError(f"'dt' must be positive, got {dt}", where)
        return cls(
            dt=dt,
            max_episode_length_sec=length,
            max_episode_random_scaling=random_scaling,
        )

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
        _refuse_unknown(data, _field_names(cls), where)
        morph = data.get("morph", cls.morph)
        if morph not in ROBOT_MORPHS:
            raise SpecError(f"'morph' must be URDF or MJCF, got {morph!r}", where)
        return cls(
            file=str(_require(data, "file", where)),
            morph=morph,
            pos=_vector(data.get("pos", cls.pos), 3, f"{where}.pos"),
            quat=_vector(data.get("quat", cls.quat), 4, f"{where}.quat"),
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
    #: The subterrains, as ``grid[x][y]``. Each is ``{"type": "<class>", ...its arguments}``.
    grid: list[list[dict[str, Any]]] = field(default_factory=list)
    #: Other ``TerrainLayout`` options, like ``subterrain_size`` or ``vertical_scale``
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene.terrain") -> TerrainSpec:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        terrain_type = data.get("type", cls.type)
        if terrain_type == "plane":
            return cls()
        if terrain_type != "layout":
            raise SpecError(
                f"'type' must be plane or layout, got {terrain_type!r}", where
            )
        grid = _require(data, "grid", where)
        if not isinstance(grid, list) or not grid:
            raise SpecError("'grid' must be a non-empty list", where)
        # A flat list of cells is one row, as it is for TerrainLayout
        is_single_row = all(isinstance(cell, dict) for cell in grid)
        if is_single_row:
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
    A Genesis sensor (``gs.sensors.<type>``), attached to a link of the robot.

    For an MJCF robot, ``site`` can name one of its ``<site>`` elements instead. The site then
    sets the sensor's link and offsets.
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
        """
        The class of the sensor Genesis builds, like ``IMUSensor`` for the type ``IMU``. MDP
        functions use this class as the type of their sensor parameters.
        """
        has_suffix = self.type.endswith("Sensor")
        return self.type if has_suffix else f"{self.type}Sensor"

    @classmethod
    def from_dict(cls, data: Any, where: str) -> SensorSpec:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        # A site sets the link and offsets, so a sensor on a site can't set them too
        has_site = data.get("site") is not None
        placement_keys = sorted({"link", "pos_offset", "euler_offset"} & set(data))
        if has_site and placement_keys:
            raise SpecError(
                "a sensor on a site takes its placement from the site, so "
                f"{placement_keys} would be ignored",
                where,
            )
        return cls(
            type=str(_require(data, "type", where)),
            link=_optional_name(data, "link", where),
            site=_optional_name(data, "site", where),
            pos_offset=_vector(
                data.get("pos_offset", cls.pos_offset), 3, f"{where}.pos_offset"
            ),
            euler_offset=_vector(
                data.get("euler_offset", cls.euler_offset), 3, f"{where}.euler_offset"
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
    A group of ``count`` identical objects in the scene, like obstacles, each a ``gs.morphs``
    shape.

    A ``$ref`` to the group gives the list of its objects. An event whose ``entity`` is the
    group runs once for each object.
    """

    shape: str = "Box"
    #: A Box's length, width and height, in metres
    size: tuple[float, float, float] = (0.1, 0.1, 0.1)
    #: A Sphere's or Cylinder's radius, in metres
    radius: float = 0.05
    #: A Cylinder's height, in metres
    height: float = 0.1
    count: int = 1
    #: Where the first object starts. The others start in a row after it, along x. None puts
    #: the first object on the ground, ``DEFAULT_OBJECT_X_M`` along x from the world's origin.
    pos: tuple[float, float, float] | None = None
    #: Whether the objects are fixed in place. Otherwise they move when something hits them.
    fixed: bool = False
    #: RGB or RGBA colors. The objects take them in turn. Empty keeps Genesis's default color.
    colors: list[tuple[float, ...]] = field(default_factory=list)

    @property
    def half_height(self) -> float:
        """How high the object's center is when the object rests on the ground, in metres."""
        if self.shape == "Box":
            return self.size[2] / 2
        if self.shape == "Cylinder":
            return self.height / 2
        return self.radius

    @property
    def spacing(self) -> float:
        """The distance between the centers of two neighbors in the starting row, in metres."""
        length_along_row = self.size[0] if self.shape == "Box" else 2 * self.radius
        return round(length_along_row + OBJECT_GAP_M, POSITION_DECIMALS)

    def start(self, index: int) -> tuple[float, float, float]:
        """Where object ``index`` starts, before any event moves it."""
        first = self.pos
        if first is None:
            first = (DEFAULT_OBJECT_X_M, 0.0, self.half_height)
        x, y, z = first
        return (round(x + index * self.spacing, POSITION_DECIMALS), y, z)

    @classmethod
    def from_dict(cls, data: Any, where: str) -> ObjectSpec:
        data = _object(data, where)
        shape = data.get("shape", cls.shape)
        if shape not in OBJECT_SHAPES:
            raise SpecError(
                f"'shape' must be one of {sorted(OBJECT_SHAPES)}, got {shape!r}", where
            )
        # Only the size parameters of this shape are known. A Box has no radius, for example.
        known = {"shape", "count", "pos", "fixed", "colors", *OBJECT_SHAPES[shape]}
        _refuse_unknown(data, known, where)
        count = _positive_whole(data.get("count", cls.count), f"{where}.count")
        fixed = _boolean(data.get("fixed", cls.fixed), f"{where}.fixed")
        raw_colors = data.get("colors", [])
        cls._check_colors(raw_colors, where)

        size = _vector(data.get("size", cls.size), 3, f"{where}.size")
        radius = _number(data.get("radius", cls.radius), f"{where}.radius")
        height = _number(data.get("height", cls.height), f"{where}.height")
        pos = data.get("pos")
        if pos is not None:
            pos = _vector(pos, 3, f"{where}.pos")
        colors = [
            _vector(color, len(color), f"{where}.colors[{i}]")
            for i, color in enumerate(raw_colors)
        ]
        spec = cls(
            shape=shape,
            size=size,
            radius=radius,
            height=height,
            count=count,
            pos=pos,
            fixed=fixed,
            colors=colors,
        )
        spec._check_sizes(where)
        return spec

    @staticmethod
    def _check_colors(colors: Any, where: str) -> None:
        """Raise a SpecError unless ``colors`` is a list of lists of 3 or 4 items."""
        if not isinstance(colors, list):
            raise SpecError(f"'colors' must be a list, got {colors!r}", where)
        for i, color in enumerate(colors):
            if not isinstance(color, (list, tuple)) or len(color) not in COLOR_LENGTHS:
                raise SpecError(
                    f"expected 3 or 4 numbers, RGB or RGBA, got {color!r}",
                    f"{where}.colors[{i}]",
                )

    def _check_sizes(self, where: str) -> None:
        """Raise a SpecError if one of the shape's sizes isn't positive."""
        for name in OBJECT_SHAPES[self.shape]:
            value = getattr(self, name)
            numbers = value if isinstance(value, tuple) else (value,)
            all_positive = all(number > 0 for number in numbers)
            if not all_positive:
                raise SpecError(
                    f"'{name}' must be positive, got {value}", f"{where}.{name}"
                )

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
            data["colors"] = [list(color) for color in self.colors]
        return data


@dataclass
class CameraSpec:
    """The camera that records training videos."""

    pos: tuple[float, float, float] = (-2.0, -1.5, 1.75)
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: The width and height of the video, in pixels
    res: tuple[int, int] = (1280, 720)
    #: The vertical field of view, in degrees
    fov: float = 40
    follow_robot: bool = True

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene.camera") -> CameraSpec:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        defaults = cls()
        width, height = _vector(data.get("res", defaults.res), 2, f"{where}.res")
        return cls(
            pos=_vector(data.get("pos", defaults.pos), 3, f"{where}.pos"),
            lookat=_vector(data.get("lookat", defaults.lookat), 3, f"{where}.lookat"),
            res=(int(width), int(height)),
            fov=_number(data.get("fov", defaults.fov), f"{where}.fov"),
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
    #: Groups of objects, like obstacles. A ``$ref`` to a group is ``objects.<name>``.
    objects: dict[str, ObjectSpec] = field(default_factory=dict)
    camera: CameraSpec | None = field(default_factory=CameraSpec)
    #: ``gs.options.SimOptions`` options, without ``dt``, which is set in the env options
    sim: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_SIM_OPTIONS))
    #: ``gs.options.RigidOptions`` options. ``constraint_solver`` is a name, like ``"Newton"``.
    rigid: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any, where: str = "scene") -> SceneSpec:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        raw_sensors = _object(data.get("sensors"), f"{where}.sensors")
        raw_objects = _object(data.get("objects"), f"{where}.objects")
        for name in raw_objects:
            # The exported code uses the group's name as an attribute of the environment
            is_identifier = isinstance(name, str) and name.isidentifier()
            if not is_identifier:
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

        robot = RobotSpec.from_dict(_require(data, "robot", where), f"{where}.robot")
        terrain = TerrainSpec.from_dict(data.get("terrain"), f"{where}.terrain")
        sensors = {
            name: SensorSpec.from_dict(sensor, f"{where}.sensors.{name}")
            for name, sensor in raw_sensors.items()
        }
        objects = {
            name: ObjectSpec.from_dict(obj, f"{where}.objects.{name}")
            for name, obj in raw_objects.items()
        }
        # A spec without a camera gets the default camera. A null camera turns it off.
        camera = data.get("camera", {})
        if camera is not None:
            camera = CameraSpec.from_dict(camera, f"{where}.camera")
        return cls(
            robot=robot,
            terrain=terrain,
            sensors=sensors,
            objects=objects,
            camera=camera,
            sim=_object(data.get("sim", DEFAULT_SIM_OPTIONS), f"{where}.sim"),
            rigid=_object(data.get("rigid"), f"{where}.rigid"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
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
        is_identifier = isinstance(manager_id, str) and manager_id.isidentifier()
        if not is_identifier:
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
        _refuse_unknown(data, _field_names(cls), where)
        defaults = cls()
        return cls(
            every_n_iterations=_positive_whole(
                data.get("every_n_iterations", defaults.every_n_iterations),
                f"{where}.every_n_iterations",
            ),
            length_sec=_number(
                data.get("length_sec", defaults.length_sec), f"{where}.length_sec"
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

    runner: str = RUNNER
    num_envs: int = 4096
    max_iterations: int = 500
    cfg: dict[str, Any] = field(default_factory=dict)
    video: VideoSpec | None = field(default_factory=VideoSpec)

    @classmethod
    def from_dict(cls, data: Any, where: str = "training") -> TrainingSpec:
        data = _object(data, where)
        _refuse_unknown(data, _field_names(cls), where)
        runner = data.get("runner", RUNNER)
        if runner != RUNNER:
            raise SpecError(
                f"only the {RUNNER} runner is supported, got {runner!r}", where
            )
        cfg = copy.deepcopy(_object(data.get("cfg"), f"{where}.cfg"))
        # The rest of the config is only for rsl_rl. This number is also used to record the
        # training videos, so it's checked here.
        if "num_steps_per_env" in cfg:
            _positive_whole(cfg["num_steps_per_env"], f"{where}.cfg.num_steps_per_env")

        num_envs = _positive_whole(
            data.get("num_envs", cls.num_envs), f"{where}.num_envs"
        )
        max_iterations = _positive_whole(
            data.get("max_iterations", cls.max_iterations), f"{where}.max_iterations"
        )
        # Training without a "video" setting records with the defaults. Null turns videos off.
        video = data.get("video", {})
        if video is not None:
            video = VideoSpec.from_dict(video, f"{where}.video")
        return cls(
            runner=runner,
            num_envs=num_envs,
            max_iterations=max_iterations,
            cfg=cfg,
            video=video,
        )

    @property
    def steps_per_iteration(self) -> int:
        """How many steps each environment takes in one training iteration."""
        return self.cfg.get("num_steps_per_env", DEFAULT_STEPS_PER_ENV)

    @property
    def logs_to_wandb(self) -> bool:
        """Whether ``cfg`` logs to Weights & Biases, in any form rsl_rl takes."""
        logger = self.cfg.get("logger")
        if isinstance(logger, dict):
            logger = logger.get("class_name")
        return logger in ("wandb", "WandbLogWriter")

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
        _refuse_unknown(data, _field_names(cls), "spec")
        raw_managers = data.get("managers", [])
        if not isinstance(raw_managers, list):
            raise SpecError("'managers' must be a list", "spec")
        managers = [
            ManagerSpec.from_dict(item, f"managers[{i}]")
            for i, item in enumerate(raw_managers)
        ]
        seen_ids: set[str] = set()
        for i, manager in enumerate(managers):
            if manager.id in seen_ids:
                raise SpecError(
                    f"duplicate manager id '{manager.id}'", f"managers[{i}]"
                )
            seen_ids.add(manager.id)
        imports = data.get("imports", [])
        is_list_of_names = isinstance(imports, list) and all(
            isinstance(module, str) for module in imports
        )
        if not is_list_of_names:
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


def default_settings() -> dict[str, dict[str, Any]]:
    """
    The default of every optional setting in a spec's sections, as JSON, for the studio's forms.
    A required setting, like the robot's file, has no default and is left out.
    """
    sections = {
        "env": EnvOptions,
        "robot": RobotSpec,
        "terrain": TerrainSpec,
        "camera": CameraSpec,
        "training": TrainingSpec,
        "object": ObjectSpec,
    }
    return {name: _field_defaults(cls) for name, cls in sections.items()}


def _field_defaults(cls: type) -> dict[str, Any]:
    defaults = {}
    for dataclass_field in fields(cls):
        if dataclass_field.default is not MISSING:
            defaults[dataclass_field.name] = dataclass_field.default
        elif dataclass_field.default_factory is not MISSING:
            defaults[dataclass_field.name] = dataclass_field.default_factory()
    # Writing and reading the JSON turns tuples into lists. asdict is called for the values
    # JSON can't hold, which are dataclasses, like the training's VideoSpec.
    return json.loads(json.dumps(defaults, default=asdict))
