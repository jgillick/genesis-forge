"""
The catalog of everything a spec can name: managers, MDP functions, value classes,
subterrains, and Genesis's sensors and ray patterns, each with its parameters described as
JSON Schema.

The catalog is read from the code. Manager parameters come from ``__init__`` signatures, and
MDP function parameters from dataclass fields. Adding a class to the library adds it to the
catalog, with nothing else to register.
"""

from __future__ import annotations

import ast
import dataclasses
import enum
import importlib
import inspect
import json
import logging
import re
import textwrap
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin

import genesis as gs

from genesis_forge import managers as manager_module
from genesis_forge import mdp
from genesis_forge import terrain as terrain_module
from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managed_env import ManagedEnvironment
from genesis_forge.managers import BaseManager
from genesis_forge.managers.actuator.noisy_value import NoisyValue
from genesis_forge.managers.config.mdp_fn import (
    DurationEventMdpFn,
    EventMdpFn,
    MdpFn,
)
from genesis_forge.managers.monitor import MotorSpec
from genesis_forge.terrain.subterrains import Subterrain

from .schema import ROBOT_MORPHS, SpecError

logger = logging.getLogger(__name__)

# The category of an MDP function, and of the function a config item takes. For most items, the
# two are the same. The event items differ:
#   - "startup" and "reset" items take an "event" function
#   - "event" items run on an interval, and take an "event" or a "duration_event" function
FunctionCategory = Literal[
    "reward",
    "termination",
    "observation",
    "startup",
    "reset",
    "event",
    "duration_event",
    "any",
]

# The built-in MDP modules, and the category of their functions. A spec names a built-in
# function relative to genesis_forge.mdp, like "rewards.base_height".
BUILTIN_FUNCTION_MODULES: dict[str, FunctionCategory] = {
    "rewards": "reward",
    "terminations": "termination",
    "observations": "observation",
    "reset": "event",
    "randomize": "event",
    "events": "event",
}

# The type of each manager class and its subclasses, which the studio groups managers by. The
# first match wins, so a subclass has to come before its base class.
MANAGER_TYPES: list[tuple[str, str]] = [
    ("RewardManager", "reward"),
    ("TerminationManager", "termination"),
    ("ObservationManager", "observation"),
    ("ActuatorManager", "actuator"),
    ("BaseActionManager", "action"),
    ("EntityManager", "entity"),
    ("EventManager", "event"),
    ("ContactManager", "contact"),
    ("TerrainManager", "terrain"),
    ("CommandManager", "command"),
    ("Monitor", "monitor"),
]

# The config item TypedDicts, and the category of function each one's "fn" takes
CONFIG_FN_CATEGORIES: dict[str, FunctionCategory] = {
    "RewardConfig": "reward",
    "TerminationConfig": "termination",
    "ObservationConfig": "observation",
    "StartupEventConfig": "startup",
    "ResetEventConfig": "reset",
    "IntervalEventConfig": "event",
    # For the deprecated EntityManager, so specs that still use it can be edited
    "EntityResetConfig": "reset",
    "MonitorConfig": "any",
}

# Plain classes a manager argument can be. A spec writes them as {"$obj": name, "args": {...}}.
VALUE_CLASSES: dict[str, type] = {"NoisyValue": NoisyValue, "MotorSpec": MotorSpec}

# The gs.options classes a spec can set options of, by their key in the spec's scene. Each has
# the options to leave out of the catalog. Both leave out dt, which the env options set.
GENESIS_OPTIONS: dict[str, tuple[str, frozenset[str]]] = {
    "sim": ("SimOptions", frozenset({"dt"})),
    "rigid": ("RigidOptions", frozenset({"dt"})),
}

# The options to leave out of the catalog for the robot's morph:
#   - The spec's robot has its own fields for the file and pose
#   - coacd_options takes a CoacdOptions object, which JSON can't hold
#   - enable_custom_vverts is for Genesis's deformable entities
ROBOT_MORPH_LEFT_OUT = frozenset(
    {"file", "pos", "quat", "euler", "coacd_options", "enable_custom_vverts"}
)

# The options to leave out of the catalog for a sensor. The spec's sensor has its own fields
# for the placement, and the catalog lists the ray patterns separately.
SENSOR_LEFT_OUT = frozenset(
    {"entity_idx", "link_idx_local", "pos_offset", "euler_offset", "pattern"}
)

# Types that are written as plain JSON, so a $ref can't point to one
_PLAIN_TYPES = (int, float, bool, str, bytes, type(None), dict, list, tuple, set)

# Names in an unresolved hint that aren't classes a $ref could point to
_TYPING_NAMES = frozenset(
    {"None", "Any", "Literal", "Callable", "Mapping", "Sequence", "ClassVar"}
)

# A capitalized name in a hint's source, with any modules before it, like "gs.RigidEntity"
_CLASS_NAME = re.compile(r"[\w.]*[A-Z]\w*")

# The last line of a docstring when it lists tags, like "Tags: posture, joints", after an
# empty line
_TAGS_LINE = re.compile(r"\n\s*\n\s*Tags:([^\n]*)\s*$")

# The word "deprecated" at the start of a docstring's paragraph, with or without a parenthesis
_DEPRECATED = re.compile(r"(?:\A|\n\s*\n)\s*\(?deprecated\b", re.IGNORECASE)

# The first line of an entry in an "Args:" section: "name: text" or "name (type): text"
_GOOGLE_ENTRY = re.compile(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")

# The body of a numpydoc "Parameters" section, up to the next underlined heading or the end
_NUMPYDOC_SECTION = re.compile(
    r"^Parameters\n-+\n(.*?)(?=^\S[^\n]*\n-+\n|\Z)", re.DOTALL | re.MULTILINE
)

# The first line of an entry in a numpydoc "Parameters" section: "name : type"
_NUMPYDOC_ENTRY = re.compile(r"^(\w+)\s*:")

# The sentence in a numpydoc description that gives the default, like "Defaults to 0.5."
_DEFAULT_SENTENCE = re.compile(r"\s*Defaults to .+?\.(?=\s+[A-Z]|$)")


def option_enum(cls: type, name: str) -> type[enum.Enum] | None:
    """
    The enum that an option of one of Genesis's option classes takes, or None if the option
    isn't an enum. For example, ``RigidOptions.constraint_solver`` takes
    ``gs.constraint_solver``. JSON has the name of the enum's member, like ``"Newton"``.
    """
    model_field = cls.model_fields.get(name)
    if model_field is None:
        return None
    # An optional enum has the enum inside its annotation, like `constraint_solver | None`
    candidates = (model_field.annotation, *get_args(model_field.annotation))
    for candidate in candidates:
        if isinstance(candidate, type) and issubclass(candidate, enum.Enum):
            return candidate
    return None


@dataclass(frozen=True)
class UnresolvedHint:
    """A hint that couldn't be evaluated, kept as its source text for its class names."""

    source: str

    @property
    def class_names(self) -> frozenset[str]:
        """The names of the classes in the hint, without their modules."""
        paths = _CLASS_NAME.findall(self.source)
        names = {path.rsplit(".", 1)[-1] for path in paths}
        return frozenset(names - _TYPING_NAMES)


@dataclass
class ParamInfo:
    """One constructor parameter or dataclass field."""

    name: str
    #: The resolved type, an :class:`UnresolvedHint`, or None when it has no hint
    annotation: Any
    required: bool
    #: The default, as JSON. Only meaningful when ``has_default`` is True.
    default: Any = None
    #: Whether there's a default that JSON can hold. When JSON can't hold the default, this and
    #: ``required`` are both False.
    has_default: bool = False
    #: Names of the classes a $ref here may point to. Empty when it may point to any class.
    ref_kinds: frozenset[str] = frozenset()
    #: The type as JSON Schema, from :func:`type_schema`
    schema: dict[str, Any] = field(default_factory=dict)
    #: The description from the docstring, or an empty string
    doc: str = ""

    @property
    def deprecated(self) -> bool:
        return _is_deprecated(self.doc)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"required": self.required, "schema": self.schema}
        if self.has_default:
            data["default"] = self.default
        if self.doc:
            data["doc"] = self.doc
        if self.deprecated:
            data["deprecated"] = True
        return data


@dataclass
class ManagerInfo:
    """
    A class in the catalog. This is a manager, or another class a spec can name, like a
    subterrain or one of Genesis's option classes.
    """

    name: str
    cls: type
    #: For a manager, its type in ``MANAGER_TYPES``. Otherwise, what the class is for, like
    #: "subterrain".
    type: str
    doc: str
    params: dict[str, ParamInfo]
    #: Whether the constructor also takes arguments that aren't in ``params``
    accepts_extra: bool = False
    #: Whether the docstring says the class is deprecated
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = {
            "type": self.type,
            "doc": self.doc,
            # A $ref to this class can be used for a parameter that takes any of these classes
            "kinds": [base.__name__ for base in self.cls.__mro__ if base is not object],
            "params": {name: param.to_dict() for name, param in self.params.items()},
        }
        if self.deprecated:
            data["deprecated"] = True
        return data


@dataclass
class SensorInfo(ManagerInfo):
    """One of Genesis's sensors."""

    #: The names of the ray patterns the sensor can use. Empty if it takes no pattern.
    patterns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.patterns:
            data["patterns"] = self.patterns
        return data


@dataclass
class FunctionInfo:
    """An MDP function."""

    name: str
    cls: type[MdpFn]
    category: FunctionCategory
    doc: str
    params: dict[str, ParamInfo]
    #: Topics like "posture" or "contact", from the last line of the docstring
    tags: list[str] = field(default_factory=list)
    #: Whether the docstring says the function is deprecated
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = {
            "category": self.category,
            "doc": self.doc,
            "params": {name: param.to_dict() for name, param in self.params.items()},
        }
        if self.tags:
            data["tags"] = self.tags
        if self.deprecated:
            data["deprecated"] = True
        return data


class Registry:
    """
    Everything a spec can name, read from the code.

    Args:
        imports: Modules with your own MDP functions or managers. A spec names these by their
                 full dotted path, like ``my_project.rewards.stay_upright``.
    """

    def __init__(self, imports: Sequence[str] = ()):
        self.imports = tuple(imports)
        self._namespace = self._type_namespace()
        self.managers: dict[str, ManagerInfo] = {}
        self.functions: dict[str, FunctionInfo] = {}
        self.values: dict[str, ManagerInfo] = {}
        self.subterrains: dict[str, ManagerInfo] = {}
        #: Genesis's option classes, by their key in the spec's scene, like "rigid"
        self.options: dict[str, ManagerInfo] = {}
        #: The morphs a robot can be loaded with, by name, like "URDF"
        self.morphs: dict[str, ManagerInfo] = {}
        #: Genesis's sensors that attach to a link, by name, like "IMU"
        self.sensors: dict[str, SensorInfo] = {}
        #: The patterns a sensor can cast its rays in, by name, like "GridPattern"
        self.patterns: dict[str, ManagerInfo] = {}

        for name in manager_module.__all__:
            cls = getattr(manager_module, name)
            is_abstract = name.startswith("Base")
            is_usable = self._is_manager(cls) and not is_abstract
            if is_usable:
                self.managers[name] = self._manager_info(name, cls)
        for module_name, category in BUILTIN_FUNCTION_MODULES.items():
            self._add_functions(
                getattr(mdp, module_name), module_name, category, builtin=True
            )
        for name, cls in VALUE_CLASSES.items():
            self.values[name] = self._class_info(name, cls, "value")
        for name in dir(terrain_module):
            cls = getattr(terrain_module, name)
            if (
                isinstance(cls, type)
                and issubclass(cls, Subterrain)
                and cls is not Subterrain
            ):
                self.subterrains[name] = self._class_info(name, cls, "subterrain")
        #: The class a terrain made of subterrains is built with
        self.terrain_layout = self._class_info(
            "TerrainLayout", terrain_module.TerrainLayout, "terrain"
        )

        for key, (class_name, left_out) in GENESIS_OPTIONS.items():
            options_class = getattr(gs.options, class_name)
            self.options[key] = self._options_info(options_class, left_out, "options")
        for name in ROBOT_MORPHS:
            morph = getattr(gs.morphs, name)
            self.morphs[name] = self._options_info(morph, ROBOT_MORPH_LEFT_OUT, "morph")
        self._add_patterns()
        self._add_sensors()

        for module_path in self.imports:
            # A function in a module named "rewards" would have the same name in a spec as a
            # built-in one, like "rewards.base_height"
            top_level_name = module_path.partition(".")[0]
            if top_level_name in BUILTIN_FUNCTION_MODULES:
                raise SpecError(
                    f"'{module_path}' has the name of a built-in MDP module; rename it",
                    "imports",
                )
            try:
                module = importlib.import_module(module_path)
            except ImportError as error:
                raise SpecError(
                    f"couldn't import '{module_path}': {error}", "imports"
                ) from error
            except SystemExit as error:
                # The module is a script, like a train.py, that ran and exited. Without this,
                # it would end the studio's process too.
                raise SpecError(
                    f"'{module_path}' calls sys.exit() when it's imported", "imports"
                ) from error
            self._add_functions(module, module_path, None, builtin=False)
            for name, cls in vars(module).items():
                # Skip the managers that the module only imports
                is_own_manager = (
                    self._is_manager(cls) and cls.__module__ == module.__name__
                )
                if is_own_manager:
                    full_name = f"{module_path}.{name}"
                    self.managers[full_name] = self._manager_info(full_name, cls)

    """
    Lookup
    """

    def manager(self, name: str) -> ManagerInfo:
        if name in self.managers:
            return self.managers[name]
        raise SpecError(
            f"unknown manager class '{name}'. Custom managers need their module in 'imports'."
        )

    def function(self, name: str) -> FunctionInfo:
        if name in self.functions:
            return self.functions[name]
        raise SpecError(
            f"unknown MDP function '{name}'. Built-in functions are named like "
            "'rewards.base_height'; your own need their module in 'imports'."
        )

    def value(self, name: str) -> ManagerInfo:
        if name in self.values:
            return self.values[name]
        raise SpecError(
            f"unknown value class '{name}', expected one of {sorted(self.values)}"
        )

    def subterrain(self, name: str) -> ManagerInfo:
        if name in self.subterrains:
            return self.subterrains[name]
        raise SpecError(
            f"unknown subterrain '{name}', expected one of {sorted(self.subterrains)}"
        )

    def to_dict(self) -> dict[str, Any]:
        """The catalog as JSON, for the studio's forms."""
        return {
            "managers": {name: info.to_dict() for name, info in self.managers.items()},
            "functions": {
                name: info.to_dict() for name, info in self.functions.items()
            },
            "values": {name: info.to_dict() for name, info in self.values.items()},
            "subterrains": {
                name: info.to_dict() for name, info in self.subterrains.items()
            },
            "options": {key: info.to_dict() for key, info in self.options.items()},
            "morphs": {name: info.to_dict() for name, info in self.morphs.items()},
            "sensors": {name: info.to_dict() for name, info in self.sensors.items()},
            "patterns": {name: info.to_dict() for name, info in self.patterns.items()},
        }

    """
    Reading the code
    """

    def _add_functions(
        self,
        module: types.ModuleType,
        prefix: str,
        category: FunctionCategory | None,
        builtin: bool,
    ) -> None:
        """
        Add a module's MDP functions to the catalog.

        Args:
            module: The module.
            prefix: What a spec writes before the names of the module's functions.
            category: The category of the functions, or None if the module can have any kind.
            builtin: Whether the module is one of Genesis Forge's own.
        """
        package = module.__name__
        for name, cls in vars(module).items():
            if not isinstance(cls, type) or not issubclass(cls, MdpFn):
                continue
            is_private = name.startswith("_")
            is_imported = not cls.__module__.startswith(package)
            # The built-in modules have capitalized base classes, like PushEvent, that their
            # functions share
            is_base_class = builtin and not name[0].islower()
            if is_private or is_imported or is_base_class:
                continue
            full_name = f"{prefix}.{name}"
            self.functions[full_name] = FunctionInfo(
                name=full_name,
                cls=cls,
                category=_function_category(cls, category),
                doc=self._first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
                tags=self._tags(cls.__doc__),
                deprecated=_is_deprecated(cls.__doc__),
            )

    def _manager_info(self, name: str, cls: type) -> ManagerInfo:
        base_names = {base.__name__ for base in cls.__mro__}
        matching_types = [
            manager_type
            for class_name, manager_type in MANAGER_TYPES
            if class_name in base_names
        ]
        info = self._class_info(
            name, cls, matching_types[0] if matching_types else "other"
        )
        # The environment passes itself as `env`, so it isn't an argument in the spec
        info.params.pop("env", None)
        return info

    def _class_info(self, name: str, cls: type, class_type: str) -> ManagerInfo:
        """Describe a class by its dataclass fields, or by its ``__init__`` signature."""
        # Genesis's ray patterns are dataclasses with no fields. Their arguments are in an
        # __init__ of their own.
        has_fields = dataclasses.is_dataclass(cls) and bool(dataclasses.fields(cls))
        if has_fields:
            return ManagerInfo(
                name=name,
                cls=cls,
                type=class_type,
                doc=self._first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
                deprecated=_is_deprecated(cls.__doc__),
            )
        signature = inspect.signature(cls.__init__)
        hints = self._hints(cls.__init__)
        params: dict[str, ParamInfo] = {}
        accepts_extra = False
        _self, *constructor_params = signature.parameters.values()
        for param in constructor_params:
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                accepts_extra = True
                continue
            has_default = param.default is not inspect.Parameter.empty
            params[param.name] = self._param(
                param.name, hints.get(param.name), has_default, param.default
            )
        self._document(params, cls)
        return ManagerInfo(
            name=name,
            cls=cls,
            type=class_type,
            doc=self._first_paragraph(cls.__doc__),
            params=params,
            accepts_extra=accepts_extra,
            deprecated=_is_deprecated(cls.__doc__),
        )

    def _add_patterns(self) -> None:
        """Add the ray patterns in ``gs.sensors``."""
        base_pattern = gs.sensors.RaycastPattern
        for name, cls in self._sensor_module_classes().items():
            if issubclass(cls, base_pattern) and cls is not base_pattern:
                self.patterns[name] = self._class_info(name, cls, "pattern")

    def _add_sensors(self) -> None:
        """Add the sensors in ``gs.sensors`` that attach to a link."""
        for name, cls in self._sensor_module_classes().items():
            model_fields = getattr(cls, "model_fields", {})
            attaches_to_link = "link_idx_local" in model_fields
            # Genesis builds its sensors from generic mixins. A mixin has a link too, but it
            # still has type parameters without a type, and can't be used as a sensor.
            generic_metadata = getattr(cls, "__pydantic_generic_metadata__", {})
            is_mixin = bool(generic_metadata.get("parameters"))
            if is_mixin or not attaches_to_link:
                continue

            info = self._options_info(cls, SENSOR_LEFT_OUT, "sensor")
            pattern_field = model_fields.get("pattern")
            pattern_class = pattern_field.annotation if pattern_field else None
            patterns = []
            if isinstance(pattern_class, type):
                patterns = [
                    pattern_name
                    for pattern_name, pattern_info in self.patterns.items()
                    if issubclass(pattern_info.cls, pattern_class)
                ]
            self.sensors[name] = SensorInfo(
                name=name,
                cls=cls,
                type=info.type,
                doc=info.doc,
                params=info.params,
                patterns=patterns,
            )

    @staticmethod
    def _sensor_module_classes() -> dict[str, type]:
        """The public classes in ``gs.sensors``, by name."""
        classes = {}
        for name, value in vars(gs.sensors).items():
            is_private = name.startswith("_")
            # Pydantic adds a class like "Mixin[int]" for each type a generic class is used with
            is_generic_alias = "[" in name
            if isinstance(value, type) and not is_private and not is_generic_alias:
                classes[name] = value
        return classes

    def _options_info(
        self, cls: type, left_out: frozenset[str], class_type: str
    ) -> ManagerInfo:
        """
        Describe one of Genesis's option classes, which are pydantic models. A default that's
        an enum is given as the name of its member, which is how a spec writes it.
        """
        docs = self._parameter_docs_by_class(cls)
        params: dict[str, ParamInfo] = {}
        for name, model_field in cls.model_fields.items():
            if name in left_out:
                continue
            default = model_field.default
            if isinstance(default, enum.Enum):
                default = default.name
            has_default = not model_field.is_required()
            param = self._param(name, model_field.annotation, has_default, default)
            param.doc = docs.get(name, "")
            params[name] = param
        return ManagerInfo(
            name=cls.__name__,
            cls=cls,
            type=class_type,
            doc=self._first_paragraph(cls.__doc__),
            params=params,
        )

    def _dataclass_params(self, cls: type) -> dict[str, ParamInfo]:
        hints = self._hints(cls)
        params = {}
        # An MdpFn with its own @dataclass decorator is made a dataclass twice. The second time
        # loses each field's default_factory, so MdpFn keeps the fields from the first time.
        declared_fields = cls.__dict__.get("_declared_fields", {})
        for final_field in dataclasses.fields(cls):
            name = final_field.name
            dataclass_field = declared_fields.get(name, final_field)
            if not dataclass_field.init:
                continue
            has_default = True
            if dataclass_field.default is not dataclasses.MISSING:
                default = dataclass_field.default
            elif dataclass_field.default_factory is not dataclasses.MISSING:
                default = dataclass_field.default_factory()
            else:
                has_default = False
                default = None
            params[name] = self._param(name, hints.get(name), has_default, default)
        self._document(params, cls)
        return params

    def _document(self, params: dict[str, ParamInfo], cls: type) -> None:
        """Give each parameter its description from the class's docstrings."""
        docs = self._parameter_docs_by_class(cls)
        for name, param in params.items():
            param.doc = docs.get(name, param.doc)

    def _param(
        self, name: str, annotation: Any, has_default: bool, default: Any
    ) -> ParamInfo:
        # JSON can't hold every default, like a contact sensor's infinite max_force. The
        # catalog leaves those defaults out.
        has_json_default = has_default and self._is_json(default)
        return ParamInfo(
            name=name,
            annotation=annotation,
            required=not has_default,
            default=self._tuples_to_lists(default) if has_json_default else None,
            has_default=has_json_default,
            ref_kinds=ref_kinds(annotation),
            schema=type_schema(annotation, self._namespace),
        )

    def _hints(self, obj: Any) -> dict[str, Any]:
        """
        The type hints of a class or function, by parameter name.

        Most of the library uses ``from __future__ import annotations``, so its hints are
        strings. Some name Genesis types that are only imported under ``TYPE_CHECKING``, and
        ``self._namespace`` has those types. A hint that can't be resolved becomes an
        :class:`UnresolvedHint`.
        """
        # Evaluating a hint can raise any exception, since a hint can be any expression
        try:
            return typing.get_type_hints(obj, localns=self._namespace)
        except Exception:
            # One bad hint fails them all, so resolve them one at a time
            return self._hints_one_by_one(obj)

    def _hints_one_by_one(self, obj: Any) -> dict[str, Any]:
        hints = {}
        # Base classes come first, so a class's own hints replace the ones it inherits
        for owner in reversed(getattr(obj, "__mro__", [obj])):
            module = inspect.getmodule(owner)
            module_names = vars(module) if module else {}
            namespace = {**module_names, **self._namespace}
            for name, hint in getattr(owner, "__annotations__", {}).items():
                if not isinstance(hint, str):
                    hints[name] = hint
                    continue
                try:
                    hints[name] = eval(hint, namespace)
                except Exception:
                    hints[name] = UnresolvedHint(hint)
        return hints

    @staticmethod
    def _type_namespace() -> dict[str, Any]:
        """
        The names that the library's hints use without importing them at runtime.

        If the installed version of Genesis doesn't have one of its types at the path here, an
        empty class with the same name stands in for it. Checking what a $ref points to still
        works then, because the check compares class names.
        """
        namespace: dict[str, Any] = {
            "Any": Any,
            "Callable": Callable,
            "Mapping": Mapping,
            "Sequence": Sequence,
            "GenesisEnv": GenesisEnv,
            "ManagedEnvironment": ManagedEnvironment,
        }
        for name, path in [
            ("RigidEntity", "genesis.engine.entities"),
            ("IMUSensor", "genesis.engine.sensors.imu"),
        ]:
            try:
                namespace[name] = getattr(importlib.import_module(path), name)
            except (ImportError, AttributeError):
                namespace[name] = type(name, (), {})
        return namespace

    @staticmethod
    def _is_manager(cls: Any) -> bool:
        return isinstance(cls, type) and issubclass(cls, BaseManager)

    @staticmethod
    def _first_paragraph(doc: str | None) -> str:
        if not doc:
            return ""
        return inspect.cleandoc(doc).split("\n\n")[0].strip()

    @staticmethod
    def _tags(doc: str | None) -> list[str]:
        """
        The tags in a docstring's last line, like ``Tags: posture, joints``.

        scripts/griffe_tags.py removes this line from the API docs, and has to look for it in
        the same place.
        """
        tags_line = _TAGS_LINE.search(inspect.cleandoc(doc or ""))
        if tags_line is None:
            return []
        tags = [tag.strip() for tag in tags_line.group(1).split(",")]
        return [tag for tag in tags if tag]

    @staticmethod
    def _parameter_docs_by_class(cls: type) -> dict[str, str]:
        """
        Each parameter's description, from the docstrings of the class and its base classes.

        Base classes are included because Genesis documents the options its sensors share, like
        ``noise``, on the base class that has them. Some classes document their arguments on
        ``__init__`` instead, so those docstrings are read too.
        """
        docs: dict[str, str] = {}
        # Base classes come first, so a class's own descriptions replace the ones it inherits
        for base in reversed(cls.__mro__):
            docs.update(_parameter_docs(base.__doc__))
            init = vars(base).get("__init__")
            docs.update(_parameter_docs(getattr(init, "__doc__", None)))
        return docs

    @staticmethod
    def _is_json(value: Any) -> bool:
        """Whether JSON can hold the value. It can't hold infinity or NaN."""
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _tuples_to_lists(cls, value: Any) -> Any:
        """The value with its tuples as lists, since JSON has no tuples."""
        if isinstance(value, (tuple, list)):
            return [cls._tuples_to_lists(item) for item in value]
        return value


"""
Types to JSON Schema
"""


def _function_category(cls: type, default: FunctionCategory | None) -> FunctionCategory:
    """The category of an MDP function: from its base class if it's an event, or ``default``."""
    if issubclass(cls, DurationEventMdpFn):
        return "duration_event"
    if issubclass(cls, EventMdpFn):
        return "event"
    return default or "any"


def _is_deprecated(doc: str | None) -> bool:
    """
    Whether the docstring of a class, parameter or config key says it's deprecated.

    Genesis Forge says so at the start of a paragraph, like "Deprecated. Pass ``entity``
    instead.", "Deprecated alias of ..." or "(deprecated) The probability ...".
    """
    return _DEPRECATED.search(doc or "") is not None


def _key_docs(config_class: type) -> dict[str, str]:
    """
    The docstrings of a TypedDict's keys. Each is the string on the line after its key. Python
    doesn't keep these strings, so they're read from the source code.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(config_class)))
    except (OSError, TypeError, SyntaxError):
        return {}
    class_definition = tree.body[0] if tree.body else None
    if not isinstance(class_definition, ast.ClassDef):
        return {}
    docs = {}
    statements = class_definition.body
    for statement, next_statement in zip(statements, statements[1:], strict=False):
        is_key = isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        )
        is_docstring = (
            isinstance(next_statement, ast.Expr)
            and isinstance(next_statement.value, ast.Constant)
            and isinstance(next_statement.value.value, str)
        )
        if is_key and is_docstring:
            docs[statement.target.id] = inspect.cleandoc(next_statement.value.value)
    return docs


def _parameter_docs(doc: str | None) -> dict[str, str]:
    """
    Each parameter's description in a docstring. Genesis Forge writes them in a Google-style
    "Args:" section, and Genesis in a numpydoc "Parameters" section.
    """
    if not doc:
        return {}
    return _google_args(doc) or _numpydoc_parameters(doc)


def _google_args(doc: str) -> dict[str, str]:
    """
    Each parameter's description in an "Args:" section.

    An entry starts with ``name: text`` or ``name (type): text``. Every entry has the same
    indent as the first one. A line with any other indent continues the entry above it.
    """
    lines = inspect.cleandoc(doc).splitlines()
    stripped_lines = [line.strip() for line in lines]
    if "Args:" not in stripped_lines:
        return {}
    section_start = stripped_lines.index("Args:") + 1

    descriptions: dict[str, list[str]] = {}
    name = None
    entry_indent = None
    for line in lines[section_start:]:
        text = line.strip()
        if not text:
            continue
        indent = len(line) - len(line.lstrip())
        # A line with no indent is after the section, like "Example::"
        if indent == 0:
            break
        entry = _GOOGLE_ENTRY.match(line)
        if entry and entry_indent in (None, indent):
            entry_indent = indent
            name = entry.group(1)
            descriptions[name] = [entry.group(2)]
        elif name:
            descriptions[name].append(text)
    return {name: " ".join(texts).strip() for name, texts in descriptions.items()}


def _numpydoc_parameters(doc: str) -> dict[str, str]:
    """
    Each parameter's description in a numpydoc "Parameters" section. The sentence that gives
    the default is removed, because the studio shows the default separately.
    """
    section = _NUMPYDOC_SECTION.search(inspect.cleandoc(doc))
    if section is None:
        return {}
    descriptions: dict[str, list[str]] = {}
    name = None
    for line in section.group(1).splitlines():
        text = line.strip()
        entry = _NUMPYDOC_ENTRY.match(line)
        if entry:
            name = entry.group(1)
            descriptions[name] = []
        elif name and text:
            descriptions[name].append(text)

    docs = {}
    for name, texts in descriptions.items():
        description = " ".join(texts)
        docs[name] = _DEFAULT_SENTENCE.sub("", description).strip()
    return docs


def union_args(annotation: Any) -> tuple[Any, ...] | None:
    """The types in a union like ``int | None``, or None for any other type."""
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        return get_args(annotation)
    return None


def is_typeddict(annotation: Any) -> bool:
    return (
        isinstance(annotation, type)
        and issubclass(annotation, dict)
        and hasattr(annotation, "__required_keys__")
    )


def is_mapping_type(origin: Any) -> bool:
    """Whether a type's origin, from ``get_origin``, is a dict or another kind of mapping."""
    return isinstance(origin, type) and issubclass(origin, Mapping)


def ref_kinds(annotation: Any) -> frozenset[str]:
    """
    The class names a ``$ref`` may point to, for an argument of this type.

    Classes that are plain JSON values are left out, so ``RigidEntity | list[RigidEntity] |
    None`` gives ``{"RigidEntity"}``. An empty result means a ``$ref`` may point to anything,
    as with ``Any``.
    """
    if isinstance(annotation, UnresolvedHint):
        return annotation.class_names
    # Any is a class to Python, but it isn't the class of anything
    if annotation is Any:
        return frozenset()
    members = union_args(annotation)
    origin = get_origin(annotation)
    if members is None and origin is not None and origin is not Literal:
        members = get_args(annotation)
    if members is not None:
        return frozenset().union(*(ref_kinds(member) for member in members))

    # A TypedDict is a dict, so it counts as plain JSON too
    if not isinstance(annotation, type) or issubclass(annotation, _PLAIN_TYPES):
        return frozenset()
    return frozenset({annotation.__name__})


def type_schema(
    annotation: Any, namespace: dict[str, Any], _seen: frozenset = frozenset()
) -> dict[str, Any]:
    """
    A JSON Schema fragment for a Python type.

    Values JSON can't hold are marked with ``x-`` keys the studio understands: ``x-ref`` (class
    names a $ref may point to), ``x-fn`` (an MDP function of a category), ``x-obj`` (a value
    class) and ``x-tensor``.

    Args:
        annotation: The type.
        namespace: Extra names to resolve a TypedDict's hints with.
        _seen: The TypedDicts this type is inside of. A TypedDict that contains itself is
               described only once.
    """
    if isinstance(annotation, UnresolvedHint):
        class_names = annotation.class_names
        return {"x-ref": sorted(class_names)} if class_names else {}
    if annotation is None or annotation is Any:
        return {}
    if annotation is type(None):
        return {"type": "null"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}

    members = union_args(annotation)
    if members is not None:
        options = [type_schema(member, namespace, _seen) for member in members]
        # An empty schema allows anything, so the whole union does too
        allows_anything = {} in options
        return {} if allows_anything else {"anyOf": options}

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return {"enum": list(args)}
    if origin is typing.Annotated:
        return type_schema(args[0], namespace, _seen)
    if origin is tuple:
        # tuple[int, ...] has any number of items, all of the same type
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": type_schema(args[0], namespace, _seen)}
        return {
            "type": "array",
            "prefixItems": [type_schema(arg, namespace, _seen) for arg in args],
            "minItems": len(args),
            "maxItems": len(args),
        }
    is_sequence = isinstance(origin, type) and issubclass(origin, Sequence)
    if is_sequence or origin in (set, frozenset):
        item_schema = type_schema(args[0], namespace, _seen) if args else {}
        return {"type": "array", "items": item_schema}
    is_mapping = is_mapping_type(origin)
    if is_mapping:
        value_schema = type_schema(args[1], namespace, _seen) if args else {}
        return {"type": "object", "additionalProperties": value_schema}
    if origin is Callable:
        return {"x-fn": "any"}

    if not isinstance(annotation, type):
        return {}
    if annotation in (list, tuple, set):
        return {"type": "array"}
    if annotation is dict:
        return {"type": "object"}
    if issubclass(annotation, MdpFn):
        return {"x-fn": _function_category(annotation, "any")}
    # The managers' configs use protocols for the functions they take
    is_protocol = getattr(annotation, "_is_protocol", False)
    if is_protocol:
        return {"x-fn": "any"}
    if annotation.__name__ in VALUE_CLASSES:
        return {"x-obj": annotation.__name__}
    if issubclass(annotation, enum.Enum):
        # A spec has the name of the member, like "Newton" for Genesis's constraint_solver
        return {"enum": [member.name for member in annotation]}
    if annotation.__name__ == "Tensor":
        return {"x-tensor": True}
    is_config = is_typeddict(annotation)
    if is_config:
        return _typeddict_schema(annotation, namespace, _seen)
    return {"x-ref": sorted(ref_kinds(annotation))}


def _typeddict_schema(
    config_class: type, namespace: dict[str, Any], _seen: frozenset
) -> dict[str, Any]:
    """The schema of a TypedDict, like a RewardConfig, for :func:`type_schema`."""
    if config_class in _seen:
        return {"type": "object"}
    try:
        hints = typing.get_type_hints(
            config_class, localns=namespace, include_extras=True
        )
    except (NameError, TypeError, SyntaxError) as error:
        logger.warning(
            "couldn't read the types in %s: %s", config_class.__name__, error
        )
        hints = {}

    # Python's own __required_keys__ is wrong when the hints are strings, because it doesn't
    # see the NotRequired inside them. The resolved hints have it.
    required = []
    properties = {}
    for name, hint in hints.items():
        marker = get_origin(hint)
        value_type = hint
        is_required = config_class.__total__
        if marker in (typing.NotRequired, typing.Required):
            value_type = get_args(hint)[0]
            is_required = marker is typing.Required
        if is_required:
            required.append(name)
        properties[name] = type_schema(value_type, namespace, _seen | {config_class})

    for name, doc in _key_docs(config_class).items():
        is_deprecated = _is_deprecated(doc)
        if is_deprecated and name in properties:
            properties[name] = {**properties[name], "deprecated": True}

    category = CONFIG_FN_CATEGORIES.get(config_class.__name__)
    if category and "fn" in properties:
        properties["fn"] = {"x-fn": category}
    if category and "when" in properties:
        properties["when"] = {"x-fn": "any"}
    return {
        "type": "object",
        "title": config_class.__name__,
        "properties": properties,
        "required": sorted(required),
    }
