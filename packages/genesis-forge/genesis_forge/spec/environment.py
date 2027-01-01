"""Builds a Genesis Forge environment directly from a spec."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import genesis as gs

from genesis_forge.managed_env import ManagedEnvironment
from genesis_forge.terrain import TerrainLayout

from .refs import (
    Resolver,
    build_plan,
    fanned_out,
    item_functions,
    manager_conditions,
    object_groups,
)
from .registry import Registry, option_enum
from .schema import OBJECT_SHAPES, ObjectSpec, SensorSpec, Spec, SpecError, split_type
from .validation import require_valid


class SpecEnvironment(ManagedEnvironment):
    """
    An environment built from a :class:`~genesis_forge.spec.Spec`, with no Python to write.

    The constructor sets up the scene. :meth:`config` then makes the managers, because their
    arguments refer to the robot, terrain and sensors in the scene. Each manager is made after
    the managers it refers to.

    The training iteration is counted from the ``num_steps_per_env`` in the spec's training
    config, so a curriculum runs without setting ``steps_per_iteration``.

    Attributes:
        managers_by_id: The managers, by their id in the spec.
        sensors: The sensors, by their name in the spec.
        object_groups: The entities of each group of objects, by the group's name.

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
        require_valid(self.spec, self.registry)

        super().__init__(
            num_envs=num_envs,
            dt=self.spec.env.dt,
            max_episode_length_sec=self.spec.env.max_episode_length_sec,
            max_episode_random_scaling=self.spec.env.max_episode_random_scaling,
            steps_per_iteration=self.spec.training.steps_per_iteration,
        )
        self.managers_by_id: dict[str, Any] = {}
        #: The functions of the managers' items, by their ``$ref`` names
        self.item_functions: dict[str, Any] = {}
        self.sensors: dict[str, Any] = {}
        self.object_groups: dict[str, list[Any]] = {}
        self.terrain_layout: TerrainLayout | None = None
        self.camera = None

        self.scene = self._create_scene(headless)
        self._add_terrain()
        # The sensors and the camera attach to the robot, so it's added before them
        self._add_robot()
        self._add_objects()
        self._add_sensors()
        self._add_camera()
        if self.scene.viewer is not None:
            self.scene.viewer.follow_entity(self.robot)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> SpecEnvironment:
        """Load the spec from a JSON file."""
        return cls(Spec.from_file(path), **kwargs)

    def ref_targets(self) -> dict[str, Any]:
        """
        Everything a ``$ref`` in the spec can point to, by its ``$ref`` name: the robot, the
        terrain, the sensors, the groups of objects, the managers built so far, and the
        functions of their items.
        """
        targets: dict[str, Any] = {"robot": self.robot, "terrain": self.terrain}
        if self.terrain_layout is not None:
            targets["terrain_layout"] = self.terrain_layout
        for name, sensor in self.sensors.items():
            targets[f"sensors.{name}"] = sensor
        for name, group in self.object_groups.items():
            targets[f"objects.{name}"] = group
        targets.update(self.managers_by_id)
        targets.update(self.item_functions)
        return targets

    def config(self):
        targets = self.ref_targets()
        # The resolver keeps this dict, so what's added to it below can be a $ref target
        resolver = Resolver(
            self.registry,
            targets,
            self.num_envs,
            item_functions(self.spec),
            manager_conditions(self.spec, self.registry),
        )
        plan = build_plan(self.spec)
        groups = object_groups(self.spec)
        for name in plan.order:
            if name in plan.functions:
                function = resolver.decode(
                    plan.functions[name], None, f"managers.{name}"
                )
                targets[name] = function
                continue
            manager_id = name
            args = plan.manager_args[manager_id]
            info = self.registry.manager(self.spec.manager(manager_id).cls)
            kwargs = resolver.args(args, info.params, f"managers.{manager_id}")
            if info.type == "event":
                for mode, events in args.items():
                    decoded_events = kwargs[mode]
                    if isinstance(events, dict) and isinstance(decoded_events, dict):
                        kwargs[mode] = self._one_event_per_object(
                            decoded_events, events, groups
                        )
            self._keep_functions(manager_id, kwargs)
            instance = info.cls(self, **kwargs)
            targets[manager_id] = instance
            self.managers_by_id[manager_id] = instance

    def _keep_functions(self, manager_id: str, args: dict[str, Any]) -> None:
        """Remember the functions in a manager's decoded arguments, by their ``$ref`` names."""
        for param, items in args.items():
            if not isinstance(items, dict):
                continue
            for item_name, item in items.items():
                if isinstance(item, dict) and "fn" in item:
                    name = f"{manager_id}.{param}.{item_name}"
                    self.item_functions[name] = item["fn"]

    @staticmethod
    def _one_event_per_object(
        decoded_events: dict[str, Any],
        spec_events: dict[str, Any],
        groups: dict[str, int],
    ) -> dict[str, Any]:
        """
        Replace each event whose entity is a group of objects with one event per object, named
        ``<event>_<i>``. Each event gets its own copy of the function, because a function holds
        state for its entity.

        Args:
            decoded_events: One of an EventManager's arguments, like ``on_reset``, decoded.
            spec_events: The same argument, as the spec has it.
            groups: How many objects each group has, by its ``$ref`` name.
        """
        events: dict[str, Any] = {}
        for name, item in decoded_events.items():
            group = fanned_out(spec_events[name], groups)
            if group is None:
                events[name] = item
                continue
            for i, entity in enumerate(item["fn"].entity):
                events[f"{name}_{i}"] = {
                    **item,
                    "fn": dataclasses.replace(item["fn"], entity=entity),
                }
        return events

    """
    The scene, in __init__
    """

    def _create_scene(self, headless: bool) -> gs.Scene:
        scene = self.spec.scene
        return gs.Scene(
            show_viewer=not headless,
            sim_options=self._options(
                gs.options.SimOptions, {**scene.sim, "dt": self.dt}
            ),
            rigid_options=self._options(gs.options.RigidOptions, scene.rigid),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
        )

    def _add_terrain(self) -> None:
        terrain = self.spec.scene.terrain
        if terrain.type != "layout":
            self.terrain = self.scene.add_entity(gs.morphs.Plane())
            return
        grid = [[self._subterrain(cell) for cell in row] for row in terrain.grid]
        self.terrain_layout = TerrainLayout(self.scene, grid=grid, **terrain.options)
        self.terrain = self.terrain_layout.entity

    def _add_robot(self) -> None:
        robot = self.spec.scene.robot
        morph = getattr(gs.morphs, robot.morph)
        self.robot = self.scene.add_entity(
            morph(file=robot.file, pos=robot.pos, quat=robot.quat, **robot.options)
        )

    def _add_objects(self) -> None:
        for name, obj in self.spec.scene.objects.items():
            self.object_groups[name] = [
                self.scene.add_entity(
                    self._object_morph(obj, i), **self._surface(obj, i)
                )
                for i in range(obj.count)
            ]

    def _add_sensors(self) -> None:
        sensors = self.spec.scene.sensors
        # Only read the sites if a sensor uses one, because reading them recompiles the robot's
        # MJCF
        uses_sites = any(sensor.site is not None for sensor in sensors.values())
        sites = self._sites() if uses_sites else {}
        for name, sensor in sensors.items():
            self.sensors[name] = self.scene.add_sensor(
                self._sensor_options(name, sensor, sites)
            )

    def _add_camera(self) -> None:
        camera = self.spec.scene.camera
        if camera is None:
            return
        self.camera = self.scene.add_camera(
            pos=camera.pos,
            lookat=camera.lookat,
            res=camera.res,
            fov=camera.fov,
            env_idx=0,
            debug=True,
        )
        if camera.follow_robot:
            self.camera.follow_entity(self.robot)

    def _subterrain(self, cell: dict[str, Any]) -> Any:
        """One cell of the terrain's grid, from ``{"type": "<class>", ...its arguments}``."""
        class_name, args = split_type(cell)
        return self.registry.subterrain(class_name).cls(**args)

    @staticmethod
    def _object_morph(obj: ObjectSpec, index: int) -> Any:
        """The ``gs.morphs`` shape of one object in a group, at its starting position."""
        args = {name: getattr(obj, name) for name in OBJECT_SHAPES[obj.shape]}
        args["pos"] = obj.start(index)
        if obj.fixed:
            args["fixed"] = True
        return getattr(gs.morphs, obj.shape)(**args)

    @staticmethod
    def _surface(obj: ObjectSpec, index: int) -> dict[str, Any]:
        """The ``surface`` argument with an object's color. Empty if its group has no colors."""
        if not obj.colors:
            return {}
        color = obj.colors[index % len(obj.colors)]
        return {"surface": gs.surfaces.Rough(color=color)}

    @staticmethod
    def _options(cls: type, values: dict[str, Any]) -> Any:
        """
        One of Genesis's option classes, with the spec's values. An enum's value is the name of
        its member in the spec, like ``"Newton"`` for ``gs.constraint_solver.Newton``.
        """
        options = {}
        for name, value in values.items():
            enum_class = option_enum(cls, name)
            is_member_name = enum_class is not None and isinstance(value, str)
            options[name] = enum_class[value] if is_member_name else value
        return cls(**options)

    def _sites(self) -> dict[str, Any]:
        """The robot's MJCF sites, by name."""
        # mjcf_sites needs MuJoCo, so import it only for a spec with a sensor on a site
        from genesis_forge.mjcf import mjcf_sites

        try:
            return mjcf_sites(self.robot)
        except ValueError as error:
            raise SpecError(str(error), "scene.robot") from error

    def _sensor_options(
        self, name: str, sensor: SensorSpec, sites: dict[str, Any]
    ) -> Any:
        """
        The ``gs.sensors`` options for a sensor in the spec, attached to its robot link or
        its site.
        """
        options = dict(sensor.options)
        pattern = options.get("pattern")
        if isinstance(pattern, dict):
            pattern_name, pattern_args = split_type(pattern)
            pattern_class = getattr(gs.sensors, pattern_name)
            options["pattern"] = pattern_class(**pattern_args)
        try:
            sensor_class = getattr(gs.sensors, sensor.type)
        except AttributeError as error:
            raise SpecError(
                f"unknown sensor type '{sensor.type}'", f"scene.sensors.{name}"
            ) from error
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
            except ValueError as error:
                raise SpecError(str(error), where) from error
            return sensor_class(**placement, **options)
        if sensor.link is not None:
            # Genesis raises its own exception class for a link the robot doesn't have
            try:
                options["link_idx_local"] = self.robot.get_link(sensor.link).idx_local
            except Exception as error:
                raise SpecError(
                    f"the robot has no link '{sensor.link}'", f"scene.sensors.{name}"
                ) from error
        return sensor_class(
            entity_idx=self.robot.idx,
            pos_offset=sensor.pos_offset,
            euler_offset=sensor.euler_offset,
            **options,
        )
