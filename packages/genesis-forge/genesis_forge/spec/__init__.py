"""
Environments described as JSON, for building experiments without writing Python.

A :class:`Spec` holds the scene, managers, MDP functions and training settings of an
experiment. :class:`SpecEnvironment` builds it, and :class:`Registry` lists everything a spec
can name, with each parameter described as JSON Schema::

    from genesis_forge.spec import SpecEnvironment

    env = SpecEnvironment.from_file("spec.json", num_envs=4096)

:func:`export` writes a spec out as a project of plain Python, for when it needs what only
code can do.
"""

from .codegen import export, project_files
from .environment import SpecEnvironment
from .refs import Resolver, manager_order, validate
from .registry import Registry
from .schema import SCHEMA_VERSION, ManagerSpec, SceneSpec, SensorSpec, Spec, SpecError
from .upgrade import upgrade

__all__ = [
    "SCHEMA_VERSION",
    "ManagerSpec",
    "Registry",
    "Resolver",
    "SceneSpec",
    "SensorSpec",
    "Spec",
    "SpecEnvironment",
    "SpecError",
    "export",
    "manager_order",
    "project_files",
    "upgrade",
    "validate",
]
