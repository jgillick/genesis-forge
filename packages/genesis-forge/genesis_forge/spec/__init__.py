"""
Environments described as JSON, for building experiments without writing Python.

A :class:`Spec` holds the scene, managers, MDP functions and training settings of an
experiment. :class:`SpecEnvironment` builds it, and :class:`Registry` lists everything a spec
can name, with each parameter described as JSON Schema::

    from genesis_forge.spec import SpecEnvironment

    env = SpecEnvironment.from_file("spec.json", num_envs=4096)
"""

from .environment import SpecEnvironment
from .refs import Resolver, manager_order, validate
from .registry import Registry
from .schema import SCHEMA_VERSION, ManagerSpec, SceneSpec, SensorSpec, Spec, SpecError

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
    "manager_order",
    "validate",
]
