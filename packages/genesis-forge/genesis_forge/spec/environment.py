from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import genesis as gs

from genesis_forge.managed_env import ManagedEnvironment
from genesis_forge.terrain import TerrainLayout

from .refs import Resolver, fanned_out, manager_order, object_groups, validate
from .registry import Registry, option_enum
from .schema import OBJECT_SHAPES, ObjectSpec, Spec, SpecError


class SpecEnvironment(ManagedEnvironment):
    """
    An environment built from a :class:`~genesis_forge.spec.Spec`, with no Python of its own.

    The scene is set up here, before the env is built, and the managers in :meth:`config`,
    after, when the robot, terrain and sensors their arguments refer to exist. Managers are
    built in dependency order, and each one is available afterwards by its spec id in
    :attr:`managers_by_id`. Each group of objects is a list of entities in
    :attr:`object_groups`, by its name.

    Args:
        spec: The spec, or its JSON as a dict.
        num_envs: The number of parallel environments.
        headless: Whether to run without the viewer.

    Example::

        env = SpecEnvironment.from_file("spec.json", num_envs=4096)
        env.build()

    Raises:
        SpecError: If the spec has problems. Every problem found is listed in the message.
    """

    def __init__(
        self, spec: Spec | dict[str, Any], num_envs: int = 1, headless: bool = True
    ):
        self.spec = spec if isinstance(spec, Spec) else Spec.from_dict(spec)
        self.registry = Registry(self.spec.imports)
        errors = validate(self.spec, self.registry)
        if errors:
            raise SpecError(
                "the spec has problems:\n" + "\n".join(f"  - {e}" for e in errors)
            )

        super().__init__(
            num_envs=num_envs,
            dt=self.spec.env.dt,
            max_episode_length_sec=self.spec.env.max_episode_length_sec,
            max_episode_random_scaling=self.spec.env.max_episode_random_scaling,
        )
        self.managers_by_id: dict[str, Any] = {}
        self.sensors: dict[str, Any] = {}
        self.object_groups: dict[str, list[Any]] = {}
        self.terrain_layout: TerrainLayout | None = None
        self.camera = None

        scene = self.spec.scene
        self.scene = gs.Scene(
            show_viewer=not headless,
            sim_options=self._options(
                gs.options.SimOptions, {**scene.sim, "dt": self.dt}
            ),
            rigid_options=self._options(gs.options.RigidOptions, scene.rigid),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
        )

        if scene.terrain.type == "layout":
            grid = [
                [
                    self.registry.subterrain(cell["type"]).cls(
                        **{k: v for k, v in cell.items() if k != "type"}
                    )
                    for cell in row
                ]
                for row in scene.terrain.grid
            ]
            self.terrain_layout = TerrainLayout(
                self.scene, grid=grid, **scene.terrain.options
            )
            self.terrain = self.terrain_layout.entity
        else:
            self.terrain = self.scene.add_entity(gs.morphs.Plane())

        morph = getattr(gs.morphs, scene.robot.morph)
        self.robot = self.scene.add_entity(
            morph(
                file=scene.robot.file,
                pos=scene.robot.pos,
                quat=scene.robot.quat,
                **scene.robot.options,
            )
        )

        for name, obj in scene.objects.items():
            self.object_groups[name] = [
                self.scene.add_entity(
                    self._object_morph(obj, i), **self._surface(obj, i)
                )
                for i in range(obj.count)
            ]

        # Only read the sites if a sensor uses one, because reading them recompiles the robot's
        # MJCF
        sites = (
            self._sites()
            if any(sensor.site is not None for sensor in scene.sensors.values())
            else {}
        )
        for name, sensor in scene.sensors.items():
            self.sensors[name] = self.scene.add_sensor(
                self._sensor_options(name, sensor, sites)
            )

        if scene.camera is not None:
            self.camera = self.scene.add_camera(
                pos=scene.camera.pos,
                lookat=scene.camera.lookat,
                res=scene.camera.res,
                fov=scene.camera.fov,
                env_idx=0,
                debug=True,
            )
            if scene.camera.follow_robot:
                self.camera.follow_entity(self.robot)
        if self.scene.viewer is not None:
            self.scene.viewer.follow_entity(self.robot)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> SpecEnvironment:
        """Load the spec from a JSON file."""
        return cls(Spec.from_file(path), **kwargs)

    def ref_targets(self) -> dict[str, Any]:
        """
        What a ``$ref`` in the spec can point to, by its name: the robot, the terrain, the
        sensors and the groups of objects, then each manager once it's built.
        """
        objects: dict[str, Any] = {"robot": self.robot, "terrain": self.terrain}
        if self.terrain_layout is not None:
            objects["terrain_layout"] = self.terrain_layout
        for name, sensor in self.sensors.items():
            objects[f"sensors.{name}"] = sensor
        for name, group in self.object_groups.items():
            objects[f"objects.{name}"] = group
        objects.update(self.managers_by_id)
        return objects

    def config(self):
        objects = self.ref_targets()
        resolver = Resolver(self.registry, objects, self.num_envs)
        groups = object_groups(self.spec)
        for manager_id in manager_order(self.spec):
            manager = self.spec.manager(manager_id)
            info = self.registry.manager(manager.cls)
            kwargs = resolver.args(manager.args, info.params, f"managers.{manager_id}")
            if info.type == "event":
                for mode, cfg in manager.args.items():
                    if isinstance(cfg, dict) and isinstance(kwargs.get(mode), dict):
                        kwargs[mode] = self._one_each(kwargs[mode], cfg, groups)
            instance = info.cls(self, **kwargs)
            objects[manager_id] = instance
            self.managers_by_id[manager_id] = instance

    @staticmethod
    def _one_each(
        decoded: dict[str, Any], cfg: dict[str, Any], groups: dict[str, int]
    ) -> dict[str, Any]:
        """
        An event config with each event given a group as its entity run once per object of
        it, as ``<event>_<i>``. Its function is copied for each, since one holds per-env state.
        """
        events: dict[str, Any] = {}
        for name, item in decoded.items():
            if not fanned_out(cfg[name], groups):
                events[name] = item
                continue
            for i, entity in enumerate(item["fn"].entity):
                events[f"{name}_{i}"] = {
                    **item,
                    "fn": dataclasses.replace(item["fn"], entity=entity),
                }
        return events

    @staticmethod
    def _object_morph(obj: ObjectSpec, index: int) -> Any:
        """The ``gs.morphs`` shape of one object of a group, where it starts."""
        args = {name: getattr(obj, name) for name in OBJECT_SHAPES[obj.shape]}
        args["pos"] = obj.start(index)
        if obj.fixed:
            args["fixed"] = True
        return getattr(gs.morphs, obj.shape)(**args)

    @staticmethod
    def _surface(obj: ObjectSpec, index: int) -> dict[str, Any]:
        """The ``surface`` argument giving one object of a group its color, if it has one."""
        if not obj.colors:
            return {}
        return {"surface": gs.surfaces.Rough(color=obj.colors[index % len(obj.colors)])}

    @staticmethod
    def _options(cls: type, values: dict[str, Any]) -> Any:
        """
        One of Genesis's option classes, from the spec's values for it. JSON names Genesis's
        enums by member, like ``"Newton"`` for ``gs.constraint_solver.Newton``.
        """
        resolved = {}
        for name, value in values.items():
            enum_cls = option_enum(cls, name)
            resolved[name] = (
                enum_cls[value] if enum_cls and isinstance(value, str) else value
            )
        return cls(**resolved)

    def _sites(self) -> dict[str, Any]:
        """The robot's MJCF sites, by name."""
        # Imported here, since it compiles the model with MuJoCo, which only a spec with a
        # sensor on a site needs
        from genesis_forge.mjcf import mjcf_sites

        try:
            return mjcf_sites(self.robot)
        except ValueError as e:
            raise SpecError(str(e), "scene.robot") from e

    def _sensor_options(self, name: str, sensor, sites: dict[str, Any]) -> Any:
        """
        The ``gs.sensors`` options for a sensor in the spec, attached to its robot link or
        its site.
        """
        options = dict(sensor.options)
        pattern = options.get("pattern")
        if isinstance(pattern, dict):
            pattern = dict(pattern)
            options["pattern"] = getattr(gs.sensors, pattern.pop("type"))(**pattern)
        try:
            sensor_cls = getattr(gs.sensors, sensor.type)
        except AttributeError as e:
            raise SpecError(
                f"unknown sensor type '{sensor.type}'", f"scene.sensors.{name}"
            ) from e
        if sensor.site is not None:
            where = f"scene.sensors.{name}.site"
            if sensor.site not in sites:
                raise SpecError(
                    f"the robot has no site '{sensor.site}'. Its sites are: "
                    f"{sorted(sites)}",
                    where,
                )
            try:
                placement = sites[sensor.site].as_sensor_kwargs()
            except ValueError as e:
                raise SpecError(str(e), where) from e
            return sensor_cls(**placement, **options)
        if sensor.link is not None:
            try:
                options["link_idx_local"] = self.robot.get_link(sensor.link).idx_local
            except Exception as e:
                raise SpecError(
                    f"the robot has no link '{sensor.link}'", f"scene.sensors.{name}"
                ) from e
        return sensor_cls(
            entity_idx=self.robot.idx,
            pos_offset=sensor.pos_offset,
            euler_offset=sensor.euler_offset,
            **options,
        )
