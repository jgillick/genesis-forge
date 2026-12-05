"""
The catalog of everything a spec can name: managers, MDP functions, value classes and
subterrains, each with its parameters described as JSON Schema.

It is read straight off the code. Manager parameters come from ``__init__`` signatures, MDP
function parameters from their dataclass fields, and both are typed, so adding a class to the
library adds it to the catalog with no extra registration.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import inspect
import json
import re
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
    ResetMdpFn,
)
from genesis_forge.managers.monitor import MotorSpec
from genesis_forge.terrain.subterrains import Subterrain

from .schema import SpecError

FunctionCategory = Literal[
    "reward", "termination", "observation", "reset", "event", "duration_event", "any"
]

# The built-in MDP modules, and what their functions are for. A spec names a built-in
# function relative to genesis_forge.mdp, like "rewards.base_height".
BUILTIN_FUNCTION_MODULES: dict[str, FunctionCategory] = {
    "rewards": "reward",
    "terminations": "termination",
    "observations": "observation",
    "reset": "reset",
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
    "EntityResetConfig": "reset",
    "EventConfig": "event",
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

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"required": self.required, "schema": self.schema}
        if self.has_default:
            data["default"] = self.default
        if self.doc:
            data["doc"] = self.doc
        return data


@dataclass
class ManagerInfo:
    name: str
    cls: type
    type: str
    doc: str
    params: dict[str, ParamInfo]
    accepts_extra: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "doc": self.doc,
            # A $ref to it satisfies an argument typed as any of these
            "kinds": [c.__name__ for c in self.cls.__mro__ if c is not object],
            "params": {name: p.to_dict() for name, p in self.params.items()},
        }


@dataclass
class FunctionInfo:
    name: str
    cls: type[MdpFn]
    category: FunctionCategory
    doc: str
    params: dict[str, ParamInfo]

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "doc": self.doc,
            "params": {name: p.to_dict() for name, p in self.params.items()},
        }


class Registry:
    """
    Everything a spec can name, read off the code.

    Args:
        imports: Modules with your own MDP functions or managers. Their functions are named
                 by their full dotted path, like ``my_project.rewards.stay_upright``.
    """

    def __init__(self, imports: Sequence[str] = ()):
        self.imports = tuple(imports)
        self._namespace = _type_namespace()
        self.managers: dict[str, ManagerInfo] = {}
        self.functions: dict[str, FunctionInfo] = {}
        self.values: dict[str, ManagerInfo] = {}
        self.subterrains: dict[str, ManagerInfo] = {}
        #: Genesis's option classes, by the scene key that holds them, like "rigid"
        self.options: dict[str, ManagerInfo] = {}

        for name in manager_module.__all__:
            cls = getattr(manager_module, name)
            if _is_manager(cls) and not name.startswith("Base"):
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
        for key, (class_name, left_out) in GENESIS_OPTIONS.items():
            self.options[key] = self._options_info(class_name, left_out)

        for module_path in self.imports:
            try:
                module = importlib.import_module(module_path)
            except ImportError as e:
                raise SpecError(
                    f"couldn't import '{module_path}': {e}", "imports"
                ) from e
            self._add_functions(module, module_path, None, builtin=False)
            for name, cls in vars(module).items():
                if _is_manager(cls) and cls.__module__ == module.__name__:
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
                doc=_first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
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
        if dataclasses.is_dataclass(cls):
            return ManagerInfo(
                name=name,
                cls=cls,
                type=type,
                doc=_first_paragraph(cls.__doc__),
                params=self._dataclass_params(cls),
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
        return ManagerInfo(
            name=name,
            cls=cls,
            type=type,
            doc=_first_paragraph(cls.__doc__),
            params=params,
            accepts_extra=accepts_extra,
        )

    def _options_info(self, class_name: str, left_out: frozenset[str]) -> ManagerInfo:
        """
        One of Genesis's option classes, which are pydantic models. Their enums, like the
        constraint solver, are written by member name, and each option's description is read
        from the docstring's numpydoc "Parameters" section.
        """
        import genesis as gs

        cls = getattr(gs.options, class_name)
        docs = _parameter_docs(cls.__doc__)
        params: dict[str, ParamInfo] = {}
        for name, f in cls.model_fields.items():
            if name in left_out:
                continue
            default = f.default.name if isinstance(f.default, enum.Enum) else f.default
            param = self._param(name, f.annotation, not f.is_required(), default)
            param.doc = docs.get(name, "")
            params[name] = param
        return ManagerInfo(
            name=class_name,
            cls=cls,
            type="options",
            doc=_first_paragraph(cls.__doc__),
            params=params,
        )

    def _dataclass_params(self, cls: type) -> dict[str, ParamInfo]:
        hints = self._hints(cls)
        params = {}
        for f in dataclasses.fields(cls):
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
        return params

    def _param(
        self, name: str, annotation: Any, has_default: bool, default: Any
    ) -> ParamInfo:
        return ParamInfo(
            name=name,
            annotation=annotation,
            required=not has_default,
            default=_json_default(default) if has_default else None,
            has_default=has_default,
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


"""
Types to JSON Schema
"""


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


def _is_manager(cls: Any) -> bool:
    return isinstance(cls, type) and issubclass(cls, BaseManager)


def _function_category(cls: type, default: FunctionCategory | None) -> FunctionCategory:
    if issubclass(cls, DurationEventMdpFn):
        return "duration_event"
    if issubclass(cls, EventMdpFn):
        return "event"
    if issubclass(cls, ResetMdpFn):
        return "reset"
    return default or "any"


def _first_paragraph(doc: str | None) -> str:
    if not doc:
        return ""
    return inspect.cleandoc(doc).split("\n\n")[0].strip()


def _parameter_docs(doc: str | None) -> dict[str, str]:
    """
    Each parameter's description in a numpydoc "Parameters" section, without the sentence
    giving its default, which the studio shows anyway.
    """
    if not doc:
        return {}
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


def _json_default(value: Any) -> Any:
    if isinstance(value, tuple):
        value = [_json_default(v) for v in value]
    try:
        json.dumps(value)
    except TypeError:
        return None
    return value


def _union_args(tp: Any) -> tuple[Any, ...] | None:
    origin = get_origin(tp)
    if origin is Union or origin is types.UnionType:
        return get_args(tp)
    return None


def _is_typeddict(tp: Any) -> bool:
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
        args = _union_args(t)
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
            and not _is_typeddict(t)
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

    args = _union_args(tp)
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
    if _is_typeddict(tp):
        if tp in _seen:
            return {"type": "object"}
        try:
            hints = typing.get_type_hints(tp, localns=namespace, include_extras=True)
        except Exception:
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
