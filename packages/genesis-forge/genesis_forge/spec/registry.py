"""
The catalog of everything a spec can name: managers, MDP functions, value classes,
subterrains, and Genesis's sensors and ray patterns, each with its parameters described as
JSON Schema.

It is read straight off the code. Manager parameters come from ``__init__`` signatures, MDP
function parameters from their dataclass fields, and both are typed, so adding a class to the
library adds it to the catalog with no extra registration.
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

from genesis_forge import managers as manager_module
from genesis_forge import mdp
from genesis_forge import terrain as terrain_module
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

# What a function is, and also what a config item asks for: "startup" and "reset" items take
# an "event", and "event" items, which run on an interval, an "event" or a "duration_event"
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

# The built-in MDP modules, and what their functions are for. A spec names a built-in
# function relative to genesis_forge.mdp, like "rewards.base_height".
BUILTIN_FUNCTION_MODULES: dict[str, FunctionCategory] = {
    "rewards": "reward",
    "terminations": "termination",
    "observations": "observation",
    "reset": "event",
    "randomize": "event",
    "events": "event",
}

# Which manager type each manager is, for the UI to group them. Checked in order, so a
# subclass comes before its base.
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

# The config item TypedDicts, and the kind of function their "fn" takes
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

# Plain classes a manager argument can be, written as {"$obj": name, "args": {...}}
VALUE_CLASSES: dict[str, type] = {"NoisyValue": NoisyValue, "MotorSpec": MotorSpec}

# Genesis's own option classes a spec sets, by the key the scene keeps each under, and the
# options left out of it. Their dt comes from the env's.
GENESIS_OPTIONS: dict[str, tuple[str, frozenset[str]]] = {
    "sim": ("SimOptions", frozenset({"dt"})),
    "rigid": ("RigidOptions", frozenset({"dt"})),
}

# The options left out of the robot's morph's form: the spec sets the file and pose itself,
# CoacdOptions is a class of its own, and custom visual vertices are for Genesis's
# deformable entities
ROBOT_MORPH_LEFT_OUT = frozenset(
    {"file", "pos", "quat", "euler", "coacd_options", "enable_custom_vverts"}
)


def option_enum(cls: type, name: str) -> type[enum.Enum] | None:
    """
    The enum one of Genesis's option classes takes for ``name``, like
    ``gs.constraint_solver`` for ``RigidOptions.constraint_solver``, or None if it isn't one.
    JSON names its members by name, like ``"Newton"``.
    """
    field = cls.model_fields.get(name)
    kinds = (field.annotation, *get_args(field.annotation)) if field else ()
    return next(
        (k for k in kinds if isinstance(k, type) and issubclass(k, enum.Enum)),
        None,
    )


# A sensor's options that the spec sets in fields of its own: its link and its offset from it.
# Its pattern is picked from the patterns.
SENSOR_LEFT_OUT = frozenset(
    {"entity_idx", "link_idx_local", "pos_offset", "euler_offset", "pattern"}
)

# Types that are written as plain JSON, so they say nothing about what a $ref may point to
_PLAIN_TYPES = (int, float, bool, str, bytes, type(None), dict, list, tuple, set)

# Names in an unresolved hint that aren't classes a $ref could point to
_TYPING_NAMES = frozenset(
    {"None", "Any", "Literal", "Callable", "Mapping", "Sequence", "ClassVar"}
)


@dataclass(frozen=True)
class UnresolvedHint:
    """A hint that couldn't be evaluated, kept as its source text for its class names."""

    source: str

    @property
    def class_names(self) -> frozenset[str]:
        names = {
            name.rsplit(".", 1)[-1]
            for name in re.findall(r"[\w.]*[A-Z]\w*", self.source)
        }
        return frozenset(names - _TYPING_NAMES)


@dataclass
class ParamInfo:
    """One constructor parameter or dataclass field."""

    name: str
    #: The resolved type, an :class:`UnresolvedHint`, or None when it has no hint
    annotation: Any
    required: bool
    default: Any = None
    has_default: bool = False
    #: Class names a $ref here may point to. Empty when anything goes.
    ref_kinds: frozenset[str] = frozenset()
    schema: dict[str, Any] = field(default_factory=dict)
    #: What it's for, where the code says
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
    name: str
    cls: type
    type: str
    doc: str
    params: dict[str, ParamInfo]
    accepts_extra: bool = False
    #: On its way out, as its docstring says
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = {
            "type": self.type,
            "doc": self.doc,
            # A $ref to it satisfies an argument typed as any of these
            "kinds": [c.__name__ for c in self.cls.__mro__ if c is not object],
            "params": {name: p.to_dict() for name, p in self.params.items()},
        }
        if self.deprecated:
            data["deprecated"] = True
        return data


@dataclass
class SensorInfo(ManagerInfo):
    #: The ray patterns it casts, by name, for a sensor whose options take one
    patterns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        if self.patterns:
            data["patterns"] = self.patterns
        return data


@dataclass
class FunctionInfo:
    name: str
    cls: type[MdpFn]
    category: FunctionCategory
    doc: str
    params: dict[str, ParamInfo]
    #: What it's about, like "posture" or "contact", from the last line of its docstring
    tags: list[str] = field(default_factory=list)
    #: On its way out, as its docstring says
    deprecated: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = {
            "category": self.category,
            "doc": self.doc,
            "params": {name: p.to_dict() for name, p in self.params.items()},
        }
        if self.tags:
            data["tags"] = self.tags
        if self.deprecated:
            data["deprecated"] = True
        return data


class Registry:
    """
    Everything a spec can name, read off the code.

    Args:
        imports: Modules with your own MDP functions or managers. Their functions are named
                 by their full dotted path, like ``my_project.rewards.stay_upright``.
    """

    def __init__(self, imports: Sequence[str] = ()):
        self.imports = tuple(imports)
        self._namespace = self._type_namespace()
        self.managers: dict[str, ManagerInfo] = {}
        self.functions: dict[str, FunctionInfo] = {}
        self.values: dict[str, ManagerInfo] = {}
        self.subterrains: dict[str, ManagerInfo] = {}
        #: Genesis's option classes, by the scene key that holds them, like "rigid"
        self.options: dict[str, ManagerInfo] = {}
        #: The options of the robot's morph, by morph, like "URDF"
        self.morphs: dict[str, ManagerInfo] = {}
        #: Genesis's sensors that attach to a link, by the name a spec's sensor type gives
        self.sensors: dict[str, SensorInfo] = {}
        #: The patterns a ray-casting sensor casts its rays in, like GridPattern
        self.patterns: dict[str, ManagerInfo] = {}

        for name in manager_module.__all__:
            cls = getattr(manager_module, name)
            if self._is_manager(cls) and not name.startswith("Base"):
                self.managers[name] = self._manager_info(name, cls)
        for module_name, category in BUILTIN_FUNCTION_MODULES.items():
            self._add_functions(
                getattr(mdp, module_name), module_name, category, builtin=True
            )
        for name, cls in VALUE_CLASSES.items():
            self.values[name] = self._class_info(name, cls, type="value")
        for name in dir(terrain_module):
            cls = getattr(terrain_module, name)
            if (
                isinstance(cls, type)
                and issubclass(cls, Subterrain)
                and cls is not Subterrain
            ):
                self.subterrains[name] = self._class_info(name, cls, type="subterrain")
        #: What a terrain made of subterrains takes, besides its grid
        self.terrain_layout = self._class_info(
            "TerrainLayout", terrain_module.TerrainLayout, type="terrain"
        )
        import genesis as gs

        for key, (class_name, left_out) in GENESIS_OPTIONS.items():
            self.options[key] = self._options_info(
                getattr(gs.options, class_name), left_out, type="options"
            )
        for name in ROBOT_MORPHS:
            self.morphs[name] = self._options_info(
                getattr(gs.morphs, name), ROBOT_MORPH_LEFT_OUT, type="morph"
            )
        self._add_sensors()

        for module_path in self.imports:
            # Its functions would be named like the built-in ones, and taken for them
            if module_path.partition(".")[0] in BUILTIN_FUNCTION_MODULES:
                raise SpecError(
                    f"'{module_path}' has the name of a built-in MDP module; rename it",
                    "imports",
                )
            try:
                module = importlib.import_module(module_path)
            except ImportError as e:
                raise SpecError(
                    f"couldn't import '{module_path}': {e}", "imports"
                ) from e
            except SystemExit as e:
                # A script, like a train.py, that ran and exited. It must not end this process too.
                raise SpecError(
                    f"'{module_path}' calls sys.exit() when it's imported", "imports"
                ) from e
            self._add_functions(module, module_path, None, builtin=False)
            for name, cls in vars(module).items():
                if self._is_manager(cls) and cls.__module__ == module.__name__:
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
        package = module.__name__
        for name, cls in vars(module).items():
            if not (
                isinstance(cls, type) and issubclass(cls, MdpFn)
            ) or name.startswith("_"):
                continue
            # Skip what the module imported, and the capitalized bases (like PushEvent) the
            # built-in modules define for their functions to share
            if not cls.__module__.startswith(package):
                continue
            if builtin and not name[0].islower():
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
        manager_type = next(
            (
                t
                for base_name, t in MANAGER_TYPES
                if any(c.__name__ == base_name for c in cls.__mro__)
            ),
            "other",
        )
        info = self._class_info(name, cls, type=manager_type)
        # The env is passed by the environment itself, never by the spec
        info.params.pop("env", None)
        return info

    def _class_info(self, name: str, cls: type, type: str) -> ManagerInfo:
        # A dataclass with no fields of its own, like Genesis's ray patterns, takes its
        # arguments in an __init__ written by hand
        if dataclasses.is_dataclass(cls) and dataclasses.fields(cls):
            return ManagerInfo(
                name=name,
                cls=cls,
                type=type,
                doc=self._first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
                deprecated=_is_deprecated(cls.__doc__),
            )
        signature = inspect.signature(cls.__init__)
        hints = self._hints(cls.__init__)
        params: dict[str, ParamInfo] = {}
        accepts_extra = False
        for param in list(signature.parameters.values())[1:]:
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
            type=type,
            doc=self._first_paragraph(cls.__doc__),
            params=params,
            accepts_extra=accepts_extra,
            deprecated=_is_deprecated(cls.__doc__),
        )

    def _add_sensors(self) -> None:
        """
        Read Genesis's sensors and ray patterns off ``gs.sensors``, so whichever version is
        installed offers its own. A sensor is a concrete options class with a link to attach to;
        the generic mixins its classes are built from have a link too, but are left unbound.
        """
        import genesis as gs

        base_pattern = gs.sensors.RaycastPattern
        classes = {
            name: cls
            for name, cls in vars(gs.sensors).items()
            if isinstance(cls, type) and not name.startswith("_") and "[" not in name
        }
        for name, cls in classes.items():
            if issubclass(cls, base_pattern) and cls is not base_pattern:
                info = self._class_info(name, cls, type="pattern")
                docs = self._parameter_docs_by_class(cls)
                for param_name, param in info.params.items():
                    param.doc = docs.get(param_name, "")
                self.patterns[name] = info
        for name, cls in classes.items():
            fields = getattr(cls, "model_fields", {})
            unbound = getattr(cls, "__pydantic_generic_metadata__", {}).get(
                "parameters"
            )
            if "link_idx_local" not in fields or unbound:
                continue
            info = self._options_info(cls, SENSOR_LEFT_OUT, type="sensor", name=name)
            pattern = fields.get("pattern")
            accepts = pattern.annotation if pattern else None
            self.sensors[name] = SensorInfo(
                **{f.name: getattr(info, f.name) for f in dataclasses.fields(info)},
                patterns=[
                    p
                    for p, pattern_info in self.patterns.items()
                    if isinstance(accepts, type)
                    and issubclass(pattern_info.cls, accepts)
                ],
            )

    def _options_info(
        self,
        cls: type,
        left_out: frozenset[str],
        type: str,
        name: str | None = None,
    ) -> ManagerInfo:
        """
        One of Genesis's option classes, which are pydantic models. Their enums, like the
        constraint solver, are written by member name, and each option's description is read
        from the docstring's numpydoc "Parameters" section.
        """
        docs = self._parameter_docs_by_class(cls)
        params: dict[str, ParamInfo] = {}
        for name, f in cls.model_fields.items():
            if name in left_out:
                continue
            default = f.default.name if isinstance(f.default, enum.Enum) else f.default
            param = self._param(name, f.annotation, not f.is_required(), default)
            param.doc = docs.get(name, "")
            params[name] = param
        return ManagerInfo(
            name=name or cls.__name__,
            cls=cls,
            type=type,
            doc=self._first_paragraph(cls.__doc__),
            params=params,
        )

    def _dataclass_params(self, cls: type) -> dict[str, ParamInfo]:
        hints = self._hints(cls)
        params = {}
        # An MdpFn with its own @dataclass decorator is made a dataclass twice, and the
        # second time loses each field's default_factory. MdpFn keeps the first.
        declared = cls.__dict__.get("_declared_fields", {})
        for f in dataclasses.fields(cls):
            f = declared.get(f.name, f)
            if not f.init:
                continue
            if f.default is not dataclasses.MISSING:
                has_default, default = True, f.default
            elif f.default_factory is not dataclasses.MISSING:
                has_default, default = True, f.default_factory()
            else:
                has_default, default = False, None
            params[f.name] = self._param(
                f.name, hints.get(f.name), has_default, default
            )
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
        # A default JSON can't hold, like a contact sensor's infinite max_force, is left unsaid
        sayable = has_default and self._is_json(default)
        return ParamInfo(
            name=name,
            annotation=annotation,
            required=not has_default,
            default=self._listed(default) if sayable else None,
            has_default=sayable,
            ref_kinds=ref_kinds(annotation),
            schema=type_schema(annotation, self._namespace),
        )

    def _hints(self, obj: Any) -> dict[str, Any]:
        """
        Resolve the type hints, one at a time when they can't all be resolved together.

        Most of the library uses ``from __future__ import annotations``, and names Genesis types
        it only imports under ``TYPE_CHECKING``, so the hints are strings that need those names.
        A hint that still can't be resolved is left out, which only means anything goes there.
        """
        # localns adds the missing names, while each class in the MRO keeps its own module's globals
        try:
            return typing.get_type_hints(obj, localns=self._namespace)
        except Exception:
            pass
        hints = {}
        for klass in reversed(getattr(obj, "__mro__", [obj])):
            module = inspect.getmodule(klass)
            namespace = {**(vars(module) if module else {}), **self._namespace}
            for name, raw in getattr(klass, "__annotations__", {}).items():
                if isinstance(raw, str):
                    try:
                        hints[name] = eval(raw, namespace)
                    except Exception:
                        hints[name] = UnresolvedHint(raw)
                else:
                    hints[name] = raw
        return hints

    @staticmethod
    def _type_namespace() -> dict[str, Any]:
        """
        The names that library hints use without importing at runtime.

        Genesis types are imported when Genesis is installed. Otherwise a stand-in class of the
        same name keeps $ref kind checks working, since those compare class names.
        """
        namespace: dict[str, Any] = {
            "Any": Any,
            "Callable": Callable,
            "Mapping": Mapping,
            "Sequence": Sequence,
        }
        from genesis_forge.genesis_env import GenesisEnv
        from genesis_forge.managed_env import ManagedEnvironment

        namespace["GenesisEnv"] = GenesisEnv
        namespace["ManagedEnvironment"] = ManagedEnvironment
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
        The tags a docstring ends with, on a line of its own like ``Tags: posture, joints``. Last,
        so it's never part of the summary, and scripts/griffe_tags.py keeps it out of the API docs.
        """
        found = re.search(r"\n\s*\n\s*Tags:([^\n]*)\s*$", inspect.cleandoc(doc or ""))
        return (
            [t.strip() for t in found.group(1).split(",") if t.strip()] if found else []
        )

    @staticmethod
    def _parameter_docs_by_class(cls: type) -> dict[str, str]:
        """
        Each parameter's description, from the class that declares it: Genesis documents the
        options its sensors share, like ``noise``, on the base classes they come from. A class
        may document its arguments on its ``__init__`` instead.
        """
        docs: dict[str, str] = {}
        for klass in reversed(cls.__mro__):
            docs.update(_parameter_docs(klass.__doc__))
            init = vars(klass).get("__init__")
            docs.update(_parameter_docs(getattr(init, "__doc__", None)))
        return docs

    @staticmethod
    def _is_json(value: Any) -> bool:
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return False
        return True

    @classmethod
    def _listed(cls, value: Any) -> Any:
        """The value with its tuples as lists, the only kind JSON has."""
        if isinstance(value, (tuple, list)):
            return [cls._listed(v) for v in value]
        return value


"""
Types to JSON Schema
"""


def _function_category(cls: type, default: FunctionCategory | None) -> FunctionCategory:
    if issubclass(cls, DurationEventMdpFn):
        return "duration_event"
    if issubclass(cls, EventMdpFn):
        return "event"
    return default or "any"


def _is_deprecated(doc: str | None) -> bool:
    """
    Whether a class, parameter or config key is on its way out. Genesis Forge says so at the
    start of a paragraph of its docs: "Deprecated. Pass ``entity`` instead.", "Deprecated alias
    of ...", "(deprecated) The probability ...".
    """
    return bool(
        re.search(r"(?:\A|\n\s*\n)\s*\(?deprecated\b", doc or "", re.IGNORECASE)
    )


def _key_docs(tp: type) -> dict[str, str]:
    """
    The docstrings of a TypedDict's keys: the string written on the line after each one.
    Python keeps no record of them, so they're read from the source.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(tp)))
    except (OSError, TypeError, SyntaxError):
        return {}
    first = tree.body[0] if tree.body else None
    body = first.body if isinstance(first, ast.ClassDef) else []
    docs = {}
    for key, doc in zip(body, body[1:], strict=False):
        if (
            isinstance(key, ast.AnnAssign)
            and isinstance(key.target, ast.Name)
            and isinstance(doc, ast.Expr)
            and isinstance(doc.value, ast.Constant)
            and isinstance(doc.value.value, str)
        ):
            docs[key.target.id] = inspect.cleandoc(doc.value.value)
    return docs


def _parameter_docs(doc: str | None) -> dict[str, str]:
    """
    Each parameter's description in a docstring: a Google-style "Args:" section, as Genesis
    Forge writes them, or a numpydoc "Parameters" section, as Genesis does.
    """
    if not doc:
        return {}
    return _google_args(doc) or _numpydoc_parameters(doc)


def _google_args(doc: str) -> dict[str, str]:
    """
    The entries of an "Args:" section: ``name: text`` or ``name (type): text``, each at the
    section's indent, with any lines indented further continuing it.
    """
    lines = inspect.cleandoc(doc).splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "Args:")
    except StopIteration:
        return {}
    docs: dict[str, list[str]] = {}
    name = None
    indent = None
    for line in lines[start + 1 :]:
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        # The section ends where the docstring's own indent comes back, like at "Example::"
        if depth == 0:
            break
        entry = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", line)
        if entry and (indent is None or depth == indent):
            indent = depth
            name = entry.group(1)
            docs[name] = [entry.group(2)]
        elif name:
            docs[name].append(line.strip())
    return {name: " ".join(text).strip() for name, text in docs.items()}


def _numpydoc_parameters(doc: str) -> dict[str, str]:
    """
    The entries of a numpydoc "Parameters" section, without the sentence giving the
    default, which the studio shows anyway.
    """
    section = re.search(
        r"^Parameters\n-+\n(.*?)(?=^\S[^\n]*\n-+\n|\Z)",
        inspect.cleandoc(doc),
        re.DOTALL | re.MULTILINE,
    )
    if not section:
        return {}
    lines: dict[str, list[str]] = {}
    name = None
    for line in section.group(1).splitlines():
        head = re.match(r"^(\w+)\s*:", line)
        if head:
            name = head.group(1)
            lines[name] = []
        elif name and line.strip():
            lines[name].append(line.strip())
    return {
        name: re.sub(r"\s*Defaults to .+?\.(?=\s+[A-Z]|$)", "", " ".join(text)).strip()
        for name, text in lines.items()
    }


def union_args(tp: Any) -> tuple[Any, ...] | None:
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        return get_args(tp)
    return None


def is_typeddict(tp: Any) -> bool:
    return (
        isinstance(tp, type)
        and issubclass(tp, dict)
        and hasattr(tp, "__required_keys__")
    )


def ref_kinds(tp: Any) -> frozenset[str]:
    """
    The class names a ``$ref`` may point to, for an argument of this type.

    Only names of classes that aren't plain JSON values are collected, so ``RigidEntity |
    list[RigidEntity] | None`` gives ``{"RigidEntity"}``. An empty result means the type
    doesn't constrain it, such as ``Any`` or a hint that couldn't be resolved.
    """
    kinds: set[str] = set()

    def walk(t: Any) -> None:
        if isinstance(t, UnresolvedHint):
            kinds.update(t.class_names)
            return
        if t is None or t is Any or isinstance(t, (str, typing.TypeVar)):
            return
        args = union_args(t)
        if args is not None:
            for arg in args:
                walk(arg)
            return
        origin = get_origin(t)
        if origin is not None:
            if origin is not Literal:
                for arg in get_args(t):
                    walk(arg)
            return
        if (
            isinstance(t, type)
            and not issubclass(t, _PLAIN_TYPES)
            and not is_typeddict(t)
        ):
            kinds.add(t.__name__)

    walk(tp)
    return frozenset(kinds)


def type_schema(
    tp: Any, namespace: dict[str, Any], _seen: frozenset = frozenset()
) -> dict[str, Any]:
    """
    A JSON Schema fragment for a Python type.

    Values JSON can't hold are marked with ``x-`` keys the studio understands: ``x-ref`` (class
    names a $ref may point to), ``x-fn`` (an MDP function of a category), ``x-obj`` (a value
    class) and ``x-tensor``.
    """
    if isinstance(tp, UnresolvedHint):
        return {"x-ref": sorted(tp.class_names)} if tp.class_names else {}
    if tp is None or tp is Any or isinstance(tp, (str, typing.TypeVar)):
        return {}
    if tp is type(None):
        return {"type": "null"}
    if tp is bool:
        return {"type": "boolean"}
    if tp is int:
        return {"type": "integer"}
    if tp is float:
        return {"type": "number"}
    if tp is str:
        return {"type": "string"}

    args = union_args(tp)
    if args is not None:
        options = [type_schema(arg, namespace, _seen) for arg in args]
        if any(not option for option in options):
            return {}
        return {"anyOf": options}

    origin = get_origin(tp)
    if origin is Literal:
        return {"enum": list(get_args(tp))}
    if origin is typing.Annotated:
        return type_schema(get_args(tp)[0], namespace, _seen)
    if origin is tuple:
        items = get_args(tp)
        if len(items) == 2 and items[1] is Ellipsis:
            return {"type": "array", "items": type_schema(items[0], namespace, _seen)}
        return {
            "type": "array",
            "prefixItems": [type_schema(item, namespace, _seen) for item in items],
            "minItems": len(items),
            "maxItems": len(items),
        }
    if origin in (list, Sequence, set, frozenset) or (
        isinstance(origin, type) and issubclass(origin, Sequence) and origin is not str
    ):
        items = get_args(tp)
        return {
            "type": "array",
            "items": type_schema(items[0], namespace, _seen) if items else {},
        }
    if origin in (dict, Mapping) or (
        isinstance(origin, type) and issubclass(origin, Mapping)
    ):
        items = get_args(tp)
        return {
            "type": "object",
            "additionalProperties": type_schema(items[1], namespace, _seen)
            if items
            else {},
        }
    if origin is not None and (
        origin is Callable or getattr(origin, "__name__", "") == "Callable"
    ):
        return {"x-fn": "any"}

    if not isinstance(tp, type):
        return {}
    if tp in (list, tuple, set):
        return {"type": "array"}
    if tp is dict:
        return {"type": "object"}
    if issubclass(tp, MdpFn):
        return {"x-fn": _function_category(tp, "any")}
    if getattr(tp, "_is_protocol", False):
        # The config callback protocols stand for a plain function
        return {"x-fn": "any"}
    if tp.__name__ in VALUE_CLASSES:
        return {"x-obj": tp.__name__}
    if issubclass(tp, enum.Enum):
        # Written by name, like Genesis's constraint_solver "Newton"
        return {"enum": [member.name for member in tp]}
    if tp.__name__ == "Tensor":
        return {"x-tensor": True}
    if is_typeddict(tp):
        if tp in _seen:
            return {"type": "object"}
        try:
            hints = typing.get_type_hints(tp, localns=namespace, include_extras=True)
        except (NameError, TypeError, SyntaxError) as e:
            logger.warning("couldn't read the types in %s: %s", tp.__name__, e)
            hints = {}
        # __required_keys__ misses NotRequired written as a string annotation, so read it here
        required = []
        properties = {}
        for name, hint in hints.items():
            origin = get_origin(hint)
            if origin is typing.NotRequired or origin is typing.Required:
                hint = get_args(hint)[0]
            if origin is not typing.NotRequired and (
                tp.__total__ or origin is typing.Required
            ):
                required.append(name)
            properties[name] = type_schema(hint, namespace, _seen | {tp})
        for name, doc in _key_docs(tp).items():
            if name in properties and _is_deprecated(doc):
                properties[name] = {**properties[name], "deprecated": True}
        category = CONFIG_FN_CATEGORIES.get(tp.__name__)
        if category and "fn" in properties:
            properties["fn"] = {"x-fn": category}
        if category and "when" in properties:
            properties["when"] = {"x-fn": "any"}
        return {
            "type": "object",
            "title": tp.__name__,
            "properties": properties,
            "required": sorted(required),
        }
    return {"x-ref": sorted(ref_kinds(tp))}
