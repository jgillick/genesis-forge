"""
The catalog of everything a spec can name: managers, MDP functions, value classes,
subterrains, and Genesis's sensors and ray patterns, each with its parameters described as
JSON Schema.

The catalog is read from the code. Manager parameters come from ``__init__`` signatures, and
MDP function parameters from dataclass fields. Adding a class to the library adds it to the
catalog, with nothing else to register.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import inspect
import json
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, get_args

import genesis as gs

from genesis_forge import managers as manager_module
from genesis_forge import mdp
from genesis_forge import terrain as terrain_module
from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managed_env import ManagedEnvironment
from genesis_forge.managers import BaseManager
from genesis_forge.managers.command.command_manager import CommandRangeValue
from genesis_forge.managers.config.mdp_fn import (
    CurriculumMdpFn,
    DurationEventMdpFn,
    MdpFn,
)
from genesis_forge.mdp.curriculum import ValueCurriculumMdpFn
from genesis_forge.terrain.subterrains import Subterrain

from .docstrings import (
    first_paragraph,
    is_deprecated,
    parameter_docs,
    parameter_docs_by_class,
    tags,
)
from .json_schema import VALUE_CLASSES, function_category, type_schema
from .schema import OBJECT_SHAPES, ROBOT_MORPHS, SpecError, default_settings
from .type_hints import FunctionCategory, UnresolvedHint, is_env_condition

# The built-in MDP modules, and the category of their functions. A spec names a built-in
# function relative to genesis_forge.mdp, like "rewards.base_height".
BUILTIN_FUNCTION_MODULES: dict[str, FunctionCategory] = {
    "rewards": "reward",
    "terminations": "termination",
    "observations": "observation",
    "reset": "event",
    "randomize": "event",
    "events": "event",
    "curriculum": "curriculum",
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
    ("CurriculumManager", "curriculum"),
]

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


@dataclass
class ParamInfo:
    """One constructor parameter or dataclass field."""

    #: The resolved type, an :class:`UnresolvedHint`, or None when it has no hint
    annotation: Any
    required: bool
    #: The default, as JSON. Only meaningful when ``has_default`` is True.
    default: Any = None
    #: Whether there's a default that JSON can hold. When JSON can't hold the default, this and
    #: ``required`` are both False.
    has_default: bool = False
    #: The type as JSON Schema, from :func:`type_schema`
    schema: dict[str, Any] = field(default_factory=dict)
    #: The description from the docstring, or an empty string
    doc: str = ""

    @property
    def deprecated(self) -> bool:
        return is_deprecated(self.doc)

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
class ConditionInfo:
    """
    A manager's method that makes a condition for an item's ``when``, like the velocity
    command's ``when_stopped``.
    """

    doc: str
    params: dict[str, ParamInfo]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "params": {name: param.to_dict() for name, param in self.params.items()},
        }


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
    #: The methods of a manager that make a condition, which a $ref can call
    conditions: dict[str, ConditionInfo] = field(default_factory=dict)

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
        if self.conditions:
            data["conditions"] = {
                name: condition.to_dict() for name, condition in self.conditions.items()
            }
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
    #: Its methods that a $ref can point to, like terrain_level's subterrain. They take no
    #: arguments.
    methods: list[str] = field(default_factory=list)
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
        if self.methods:
            data["methods"] = self.methods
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

        #: The class a terrain made of subterrains is built with
        self.terrain_layout = self._class_info(
            "TerrainLayout", terrain_module.TerrainLayout, "terrain"
        )
        # The environment passes the scene, and the spec has its own field for the grid
        del self.terrain_layout.params["scene"], self.terrain_layout.params["grid"]

        self._add_managers()
        for module_name, category in BUILTIN_FUNCTION_MODULES.items():
            self._add_functions(
                getattr(mdp, module_name), module_name, category, builtin=True
            )
        for name, cls in VALUE_CLASSES.items():
            self.values[name] = self._class_info(name, cls, "value")
        self._add_subterrains()
        self._add_genesis_options()
        # Each sensor lists the patterns it can use, so the patterns are added first
        self._add_patterns()
        self._add_sensors()
        for module_path in self.imports:
            self._add_import(module_path)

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
            "terrain_layout": self.terrain_layout.to_dict(),
            "options": {key: info.to_dict() for key, info in self.options.items()},
            "morphs": {name: info.to_dict() for name, info in self.morphs.items()},
            "sensors": {name: info.to_dict() for name, info in self.sensors.items()},
            "patterns": {name: info.to_dict() for name, info in self.patterns.items()},
            "defaults": default_settings(),
            "object_shapes": [
                {"name": shape, "sizes": list(sizes)}
                for shape, sizes in OBJECT_SHAPES.items()
            ],
        }

    """
    Reading the code
    """

    def _add_managers(self) -> None:
        """Add the built-in managers."""
        for name in manager_module.__all__:
            cls = getattr(manager_module, name)
            is_abstract = name.startswith("Base")
            is_usable = self._is_manager(cls) and not is_abstract
            if is_usable:
                self.managers[name] = self._manager_info(name, cls)

    def _add_subterrains(self) -> None:
        for name in dir(terrain_module):
            cls = getattr(terrain_module, name)
            if not isinstance(cls, type) or not issubclass(cls, Subterrain):
                continue
            if cls is not Subterrain:
                self.subterrains[name] = self._class_info(name, cls, "subterrain")

    def _add_genesis_options(self) -> None:
        """Add the options a spec can set for the scene and for the robot's morph."""
        for key, (class_name, left_out) in GENESIS_OPTIONS.items():
            options_class = getattr(gs.options, class_name)
            self.options[key] = self._options_info(options_class, left_out, "options")
        for name in ROBOT_MORPHS:
            morph = getattr(gs.morphs, name)
            self.morphs[name] = self._options_info(morph, ROBOT_MORPH_LEFT_OUT, "morph")

    def _add_import(self, module_path: str) -> None:
        """Add the functions and managers in one of your own modules."""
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
            # The module is a script, like a train.py, that ran and exited. Without this, it
            # would end the studio's process too.
            raise SpecError(
                f"'{module_path}' calls sys.exit() when it's imported", "imports"
            ) from error
        self._add_functions(module, module_path, None, builtin=False)
        for name, cls in vars(module).items():
            # Skip the managers that the module only imports
            is_own_manager = self._is_manager(cls) and cls.__module__ == module.__name__
            if is_own_manager:
                full_name = f"{module_path}.{name}"
                self.managers[full_name] = self._manager_info(full_name, cls)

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
                category=function_category(cls, category),
                doc=first_paragraph(cls.__doc__),
                params=self._function_params(cls),
                tags=tags(cls.__doc__),
                methods=self._methods(cls),
                deprecated=is_deprecated(cls.__doc__),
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
        info.conditions = self._conditions(cls)
        return info

    def _conditions(self, cls: type) -> dict[str, ConditionInfo]:
        """The public methods of a manager that return a condition for an item's ``when``."""
        conditions = {}
        for name, method in inspect.getmembers(cls, inspect.isfunction):
            is_private = name.startswith("_")
            is_static = isinstance(inspect.getattr_static(cls, name), staticmethod)
            if is_private or is_static:
                continue
            try:
                returned = self._hints(method).get("return")
            except NameError:
                # Python 3.14 evaluates a method's hints when they're read, which fails when one
                # is only imported under TYPE_CHECKING. The manager can still be used.
                continue
            makes_condition = is_env_condition(returned)
            if not makes_condition:
                continue
            params, _ = self._signature_params(method)
            docs = parameter_docs(method.__doc__)
            for param_name, param in params.items():
                param.doc = docs.get(param_name, "")
            conditions[name] = ConditionInfo(first_paragraph(method.__doc__), params)
        return conditions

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
                doc=first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
                deprecated=is_deprecated(cls.__doc__),
            )
        params, accepts_extra = self._signature_params(cls.__init__)
        self._document(params, cls)
        return ManagerInfo(
            name=name,
            cls=cls,
            type=class_type,
            doc=first_paragraph(cls.__doc__),
            params=params,
            accepts_extra=accepts_extra,
            deprecated=is_deprecated(cls.__doc__),
        )

    def _signature_params(
        self, method: Callable[..., Any]
    ) -> tuple[dict[str, ParamInfo], bool]:
        """A method's parameters besides ``self``, and whether it also takes any others."""
        hints = self._hints(method)
        params: dict[str, ParamInfo] = {}
        accepts_extra = False
        _self, *own_params = inspect.signature(method).parameters.values()
        for param in own_params:
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                accepts_extra = True
                continue
            has_default = param.default is not inspect.Parameter.empty
            params[param.name] = self._param(
                hints.get(param.name), has_default, param.default
            )
        return params, accepts_extra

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
        docs = parameter_docs_by_class(cls)
        params: dict[str, ParamInfo] = {}
        for name, model_field in cls.model_fields.items():
            if name in left_out:
                continue
            default = model_field.default
            if isinstance(default, enum.Enum):
                default = default.name
            has_default = not model_field.is_required()
            param = self._param(model_field.annotation, has_default, default)
            param.doc = docs.get(name, "")
            params[name] = param
        return ManagerInfo(
            name=cls.__name__,
            cls=cls,
            type=class_type,
            doc=first_paragraph(cls.__doc__),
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
            params[name] = self._param(hints.get(name), has_default, default)
        self._document(params, cls)
        return params

    def _function_params(self, cls: type[MdpFn]) -> dict[str, ParamInfo]:
        """
        An MDP function's parameters. A curriculum function's own functions, like
        terrain_level's ``promote``, are conditions.
        """
        params = self._dataclass_params(cls)
        is_curriculum = issubclass(cls, CurriculumMdpFn)
        if not is_curriculum:
            return params
        for param in params.values():
            for variant in param.schema.get("anyOf", [param.schema]):
                category = variant.get("x-fn")
                if category == "any":
                    variant["x-fn"] = "condition"
        return params

    @staticmethod
    def _methods(cls: type[MdpFn]) -> list[str]:
        """The public methods a function adds to its base class, that take no arguments."""
        # These base classes have methods the managers call
        manager_methods = {*dir(DurationEventMdpFn), *dir(ValueCurriculumMdpFn)}
        methods = []
        for name, method in inspect.getmembers(cls, inspect.isfunction):
            is_private = name.startswith("_")
            params = list(inspect.signature(method).parameters)
            if params == ["self"] and not is_private and name not in manager_methods:
                methods.append(name)
        return methods

    def _document(self, params: dict[str, ParamInfo], cls: type) -> None:
        """Give each parameter its description from the class's docstrings."""
        docs = parameter_docs_by_class(cls)
        for name, param in params.items():
            param.doc = docs.get(name, param.doc)

    def _param(self, annotation: Any, has_default: bool, default: Any) -> ParamInfo:
        # JSON can't hold every default, like a contact sensor's infinite max_force. The
        # catalog leaves those defaults out.
        has_json_default = has_default and self._is_json(default)
        return ParamInfo(
            annotation=annotation,
            required=not has_default,
            default=self._tuples_to_lists(default) if has_json_default else None,
            has_default=has_json_default,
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
            "CommandRangeValue": CommandRangeValue,
            "CommandManager": manager_module.CommandManager,
            "TerrainManager": manager_module.TerrainManager,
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
