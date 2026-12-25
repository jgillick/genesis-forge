"""Writes a robot starter kit: a bundle, with a Python program that runs it on a robot."""

from __future__ import annotations

import dataclasses
import inspect
import textwrap
import zipfile
from collections import Counter
from importlib import metadata, resources
from pathlib import Path
from string import Template
from typing import Any

import numpy as np

from genesis_forge.managers import CommandManager
from genesis_forge.managers.action.base import BaseActionManager
from genesis_forge.managers.config import MdpFn
from genesis_forge.mdp import observations
from genesis_forge_runtime import (
    POLICY_DIRNAME,
    ActionManagerSpec,
    Bundle,
    ObservationEntry,
)

from .capture import capture_environment
from .errors import ExportError

# What each kind of action manager's targets are, by its deploy_type
TARGET_UNITS = {
    "position": "position, in radians (meters for a sliding joint)",
    "position_within_limits": "position, in radians (meters for a sliding joint)",
    "velocity": "velocity, in radians per second (meters per second for a sliding joint)",
    "torque": "torque, in newton meters (newtons for a sliding joint)",
}

FORCE_LIMITS = {
    "force_min": "the lowest torque the motor can apply, in newton meters",
    "force_max": "the highest torque the motor can apply, in newton meters",
}
POSITION_SETTINGS = {
    "default_pos": "the joint's position at the start of training, in radians",
    "kp": "how hard the motor pulls toward the target, in newton meters for each radian away",
    "kv": "how hard the motor slows the joint, in newton meters for each radian per second",
    **FORCE_LIMITS,
}
# The actuator settings that matter for each kind of target, and what each one is. The simulator
# uses no gains for a torque, and only kv for a velocity.
JOINT_SETTINGS = {
    "position": POSITION_SETTINGS,
    "position_within_limits": POSITION_SETTINGS,
    "velocity": {
        "kv": (
            "how hard the motor pushes toward the target speed, in newton meters for each radian "
            "per second away"
        ),
        **FORCE_LIMITS,
    },
    "torque": {
        "default_pos": POSITION_SETTINGS["default_pos"],
        **FORCE_LIMITS,
    },
}

# The observations that most robots have no sensor for, and what to do about each. Each follows
# "which comes straight from the simulator."
NO_SENSOR = {
    observations.entity_linear_velocity: (
        "Most robots can't measure their own linear velocity, so you'd have to estimate it, or "
        "train the policy without it."
    ),
    observations.base_height: (
        "Most robots can't measure their height above the ground, so you'd have to estimate it, "
        "or train the policy without it."
    ),
    observations.height_scan: (
        "Your robot would need its own map of the ground around it, or a policy trained without "
        "one."
    ),
}

# The observations with a value for each DOF. They read an entity's DOFs directly when they have no
# manager to say which joints to read.
DOF_OBSERVATIONS = (
    observations.entity_dofs_position,
    observations.entity_dofs_velocity,
    observations.entity_dofs_force,
)

# How long the lines of run.py's comments and the README can be
LINE_LENGTH = 88
README_LINE_LENGTH = 96


def unmeasured_observations(env: Any) -> dict[str, str]:
    """
    What the policy observes that most robots have no sensor for.

    Args:
        env: The built environment.

    Returns:
        What to do about each one, by the observation's name.
    """
    observation_manager = capture_environment(env).observation_manager
    found = {}
    for name, item in observation_manager.cfg.items():
        function = type(item.fn)
        advice = NO_SENSOR.get(function)
        if advice is not None:
            found[name] = (
                f"`{name}` uses `observations.{function.__name__}`, which comes straight from "
                f"the simulator. {advice}"
            )
    return found


def write_starter_kit(env: Any, bundle: Bundle, path: str | Path) -> Path:
    """
    Write a zip file with everything needed to start running a bundle on a robot: the bundle, a
    Python program that runs it, a README and a requirements.txt.

    The program is written for this environment. What's left to fill in is reading the robot's
    sensors, and sending the targets to its motors.

    ```python
    bundle = export(env, "./go2_walk.gfb", policy_path="policy.onnx")
    write_starter_kit(env, bundle, "./go2_walk.zip")
    ```

    Args:
        env: The built environment that the bundle was exported from.
        bundle: The bundle, from `export()`. It needs an ONNX policy.
        path: The zip file to write. A file already there is replaced.

    Returns:
        The zip file.

    Raises:
        ExportError: The bundle has no ONNX policy, or is a folder rather than a ``.gfb`` file.
    """
    return _StarterKit(env, bundle).write(Path(path))


class _StarterKit:
    """The files of a bundle's starter kit."""

    def __init__(self, env: Any, bundle: Bundle):
        if not bundle.is_archive:
            raise ExportError(
                "A starter kit needs the bundle as a .gfb file. Export it without archive=False."
            )
        has_onnx_policy = bool(bundle.policy_files) and bundle.policy_files[0].endswith(
            ".onnx"
        )
        if not has_onnx_policy:
            raise ExportError(
                "A starter kit runs the policy with ONNX, and this bundle has no ONNX policy. "
                "Export it with policy_path."
            )
        self.env = env
        self.bundle = bundle
        self.manifest = bundle.manifest
        self.name = bundle.path.stem
        self.joint_names = self.manifest.joint_names
        capture = capture_environment(env)
        #: The policy's observations as they're configured, by name
        self.observation_cfg = capture.observation_manager.cfg
        #: The action managers, by their name in the bundle
        self.action_managers = capture.action_managers
        #: The code that reads each observation of the policy's own actions, by observation name
        self.previous_actions = {
            entry.name: source
            for entry in self.manifest.observations.entries
            if (source := self._previous_actions_source(entry.name))
        }
        #: What the robot has to measure
        self.sensed = [
            entry
            for entry in self.manifest.observations.entries
            if not entry.padding and entry.name not in self.previous_actions
        ]

    def write(self, path: Path) -> Path:
        texts = {
            "run.py": self._run_py(),
            "README.md": self._readme(),
            "requirements.txt": self._requirements(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Everything goes in one folder, so unzipping the kit doesn't scatter its files
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(self.bundle.path, f"{self.name}/{self.bundle.path.name}")
            for file_name, text in texts.items():
                archive.writestr(f"{self.name}/{file_name}", text)
        return path

    @staticmethod
    def _template(name: str) -> Template:
        path = resources.files(__package__).joinpath("templates", name)
        return Template(path.read_text(encoding="utf-8"))

    @property
    def _control_hz(self) -> str:
        return f"{self.manifest.control_hz:g}"

    """
    What the environment says about each observation
    """

    def _previous_actions_source(self, name: str) -> str | None:
        """
        The code that reads an observation of the policy's own actions, or None if the
        observation is something else.
        """
        fn = self.observation_cfg[name].fn
        if not isinstance(fn, observations.current_actions):
            return None
        if fn.action_manager is None:
            return "action_processor.last_raw_actions"
        manager_name = self._manager_name(fn.action_manager)
        return f"action_processor.last_raw_actions_by_manager[{self._quoted(manager_name)}]"

    def _manager_name(self, action_manager: BaseActionManager) -> str:
        """An action manager's name in the bundle."""
        return next(
            name
            for name, manager in self.action_managers.items()
            if manager is action_manager
        )

    def _description(self, entry: ObservationEntry) -> str:
        """What an observation is, in a sentence, or an empty string if nothing says."""
        if entry.description:
            description = entry.description.rstrip(".")
            units = f", in {entry.units}" if entry.units else ""
            return f"{description}{units}."
        fn = self.observation_cfg[entry.name].fn
        if isinstance(fn, MdpFn):
            documented = type(fn)
        elif inspect.isroutine(fn):
            documented = fn
        else:
            return ""
        # Not inspect.getdoc, which finds the base class's docstring for a class without one
        doc = inspect.cleandoc(documented.__doc__ or "")
        # A dataclass without a docstring gets its signature as one
        is_signature = doc.startswith(f"{documented.__name__}(")
        if is_signature:
            return ""
        first_paragraph = " ".join(doc.split("\n\n")[0].split())
        first_sentence = first_paragraph.split(". ")[0].rstrip(".:")
        return f"{first_sentence}." if first_sentence else ""

    def _settings(self, entry: ObservationEntry) -> dict[str, Any]:
        """
        The settings of an observation's function that change its values, like normalize=True.
        They're the numbers, strings and switches that aren't the function's defaults.
        """
        fn = self.observation_cfg[entry.name].fn
        if not isinstance(fn, MdpFn):
            return {}
        settings = {}
        for field in dataclasses.fields(fn):
            value = getattr(fn, field.name)
            is_plain = isinstance(value, (bool, int, float, str))
            if is_plain and value != field.default:
                settings[field.name] = value
        # The range to divide by usually comes from the sensor, rather than from a setting
        is_normalized = isinstance(fn, observations.raycaster_distance) and fn.normalize
        if is_normalized:
            settings["max_range"] = fn.normalizing_range
        return settings

    def _joint_order(self, entry: ObservationEntry) -> list[str] | None:
        """
        The joint that each of an observation's values is for, in order, or None if it isn't
        known.
        """
        fn = self.observation_cfg[entry.name].fn
        source = getattr(fn, "action_manager", None) or getattr(
            fn, "actuator_manager", None
        )
        joints = list(getattr(source, "dofs", None) or [])
        reads_entity = source is None and isinstance(fn, DOF_OBSERVATIONS)
        if reads_entity:
            entity = fn.entity if fn.entity is not None else self.env.robot
            joints = self._entity_joints(entity, fn.dofs_idx)
        return joints if len(joints) == entry.size else None

    @staticmethod
    def _entity_joints(entity: Any, dofs_idx: Any) -> list[str]:
        """
        The joint of each of an entity's DOFs, in order. A joint with several DOFs, like a floating
        base, is there once for each.

        Args:
            entity: The robot, or whatever else has the joints.
            dofs_idx: Which of its DOFs to include, or None for all of them.
        """
        joint_of_dof = {
            dof: joint.name for joint in entity.joints for dof in joint.dofs_idx_local
        }
        names = np.array([joint_of_dof[dof] for dof in sorted(joint_of_dof)])
        return names.tolist() if dofs_idx is None else names[dofs_idx].tolist()

    def _command_names(self, entry: ObservationEntry) -> list[str] | None:
        """What each value of a command is, in order, or None if it isn't known."""
        fn = self.observation_cfg[entry.name].fn
        # A command is observed with observations.command, or the manager's own observation method
        manager = getattr(fn, "command_manager", None) or getattr(fn, "__self__", None)
        if not isinstance(manager, CommandManager):
            return None
        # A manager with an observation of its own can return more than the command
        observes_command = type(manager).observation is CommandManager.observation
        has_names = isinstance(manager.range, dict)
        return list(manager.range) if observes_command and has_names else None

    """
    run.py
    """

    def _run_py(self) -> str:
        policy = "recurrent_policy" if self._is_recurrent() else "policy"
        return self._template("run.py.tmpl").substitute(
            name=self._docstring_text(self.name),
            bundle_file=self._quoted(self.bundle.path.name),
            joints=self._joints_constant(),
            target_types=self._target_types_constant(),
            sensors="\n\n".join(self._sensor_lines(entry) for entry in self.sensed),
            control_hz=self._control_hz,
            targets=self._targets_doc(),
            policy=self._template(f"{policy}.py.tmpl").substitute().rstrip(),
            readings=self._readings_lines(),
        )

    def _is_recurrent(self) -> bool:
        """Whether the policy has a memory. Then it takes more than the observation as input."""
        import onnx

        with self.bundle.unpacked() as folder:
            policy_file = folder / POLICY_DIRNAME / self.bundle.policy_files[0]
            model = onnx.load(str(policy_file), load_external_data=False)
        return len(model.graph.input) > 1

    @staticmethod
    def _quoted(text: str) -> str:
        """A string as Python, in double quotes unless that would need escapes."""
        quoted = repr(text)
        can_use_double = '"' not in text and "\\" not in quoted
        return f'"{text}"' if can_use_double else quoted

    @staticmethod
    def _docstring_text(text: str) -> str:
        """Text that's safe inside a docstring, since a quote in a joint's name could end it."""
        return text.replace("\\", "\\\\").replace('"', '\\"')

    def _joints_constant(self) -> str:
        names = "".join(f"    {self._quoted(name)},\n" for name in self.joint_names)
        return f"JOINTS = [\n{names}]"

    def _target_types_constant(self) -> str:
        types = "".join(
            f"    {self._quoted(joint)}: {self._quoted(spec.deploy_type)},\n"
            for spec in self.manifest.actions
            for joint in spec.joint_names
        )
        return f"TARGET_TYPES = {{\n{types}}}"

    def _sensor_lines(self, entry: ObservationEntry) -> str:
        """One observation in read_sensors: a comment that says what it is, then its key."""
        values = self._values_text(entry) or self._count_text(entry)
        parts = [self._description(entry), values, self._settings_text(entry)]
        comment = " ".join(part for part in parts if part)
        indent = " " * 8
        lines = textwrap.wrap(
            comment,
            LINE_LENGTH,
            initial_indent=f"{indent}# ",
            subsequent_indent=f"{indent}# ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        return "\n".join([*lines, f"{indent}{self._quoted(entry.name)}: ...,"])

    def _settings_text(self, entry: ObservationEntry) -> str:
        """The settings an observation was trained with, or an empty string if it has none."""
        settings = [
            f"{name}={self._quoted(value) if isinstance(value, str) else value}"
            for name, value in self._settings(entry).items()
        ]
        return f"Trained with {', '.join(settings)}." if settings else ""

    @staticmethod
    def _count_text(entry: ObservationEntry) -> str:
        return "1 value." if entry.size == 1 else f"{entry.size} values."

    def _values_text(self, entry: ObservationEntry) -> str:
        """What each of an observation's values is, or an empty string if it isn't known."""
        command_names = self._command_names(entry)
        if command_names is not None:
            return f"In order: {', '.join(command_names)}."
        joints = self._joint_order(entry)
        if joints is None:
            fn = self.observation_cfg[entry.name].fn
            if not isinstance(fn, DOF_OBSERVATIONS):
                return ""
            return (
                f"{self._count_text(entry)} They're in the order of the simulator's DOFs, which "
                "may not be the order of JOINTS."
            )
        if joints == list(self.joint_names):
            return "One value for each joint, in the order of JOINTS."
        # A joint with several values is listed once, with how many it has
        counts = Counter(joints)
        listed = ", ".join(
            joint if count == 1 else f"{joint} ({count} values)"
            for joint, count in counts.items()
        )
        return f"One value for each of these joints, in order: {listed}."

    def _targets_doc(self) -> str:
        """The lines of send_to_motors's docstring that say what the targets are."""
        indent = " " * 12
        specs = self.manifest.actions
        lines = []
        for spec in specs:
            target = self._target_text(spec)
            text = f"Each is a {target}."
            if len(specs) > 1:
                joints = ", ".join(spec.joint_names)
                text = f"For {joints}, it's a {target}."
            lines += textwrap.wrap(
                self._docstring_text(text),
                LINE_LENGTH,
                initial_indent=indent,
                subsequent_indent=indent,
                break_on_hyphens=False,
            )
        return "\n".join(lines)

    @staticmethod
    def _target_text(spec: ActionManagerSpec) -> str:
        """What an action manager's targets are, like "velocity, in radians per second"."""
        return TARGET_UNITS.get(spec.deploy_type, f"{spec.deploy_type} target")

    def _readings_lines(self) -> str:
        """The lines that read the sensors, and add the policy's own actions if it observes them."""
        comment = "# Assemble observations"
        if self.previous_actions:
            comment += ", including the actions from the last step"
        lines = [comment, "readings = read_sensors()"]
        for name, source in self.previous_actions.items():
            lines.append(f"readings[{self._quoted(name)}] = {source}")
        return textwrap.indent("\n".join(lines), " " * 12) + "\n"

    """
    README.md and requirements.txt
    """

    def _readme(self) -> str:
        return self._template("README.md.tmpl").substitute(
            name=self.name,
            bundle_file=self.bundle.path.name,
            custom_processors=self._custom_processors_text(),
            warnings=self._warnings_text(),
            joints="\n\n".join(
                self._joints_text(spec) for spec in self.manifest.actions
            ),
            first_run_steps=self._first_run_steps(),
            control_hz=self._control_hz,
        )

    def _requirements(self) -> str:
        return self._template("requirements.txt.tmpl").substitute(
            runtime_version=metadata.version("genesis-forge-runtime")
        )

    def _custom_processors_text(self) -> str:
        """What to install for the action managers that have their own code on the robot."""
        paths = [spec.processor_import_path for spec in self.manifest.actions]
        modules = sorted({path.split(":")[0] for path in paths if path})
        if not modules:
            return ""
        names = ", ".join(f"`{module}`" for module in modules)
        text = (
            f"This policy also uses your own action processor, from {names}. Copy that code to "
            f"your robot too, and put it where Python can import it."
        )
        return f"\n{self._wrapped(text)}\n"

    def _warnings_text(self) -> str:
        unmeasured = unmeasured_observations(self.env)
        if not unmeasured:
            return ""
        first, *others = unmeasured.values()
        paragraphs = [f"Some values need more than a sensor. {first}", *others]
        return "\n" + "\n\n".join(map(self._wrapped, paragraphs)) + "\n"

    def _joints_text(self, action_spec: ActionManagerSpec) -> str:
        """An action manager's joints, with the actuator settings each was trained with."""
        target = f"Each target is a {self._target_text(action_spec)}."
        if action_spec.deploy_type == "torque":
            target += " It goes straight to the motor, so there are no gains to set."
        settings = self._joint_settings(action_spec)
        if not settings:
            joints = [f"- `{joint}`" for joint in action_spec.joint_names]
            lead_in = self._wrapped(f"{target} The joints are:")
            return f"{lead_in}\n\n" + "\n".join(joints)

        rows = [["joint", *settings]]
        for joint in action_spec.joint_names:
            values = [self._actuator_value(joint, setting) for setting in settings]
            rows.append([joint, *values])
        meanings = [
            self._wrapped(f"`{setting}` is {meaning}", bullet="- ")
            for setting, meaning in settings.items()
        ]
        parts = [
            self._wrapped(target),
            "These are the settings each joint was trained with:",
            f"```text\n{self._aligned(rows)}\n```",
            "\n".join(meanings),
        ]
        advice = self._motor_settings_advice(action_spec)
        if advice:
            parts.append(self._wrapped(advice))
        return "\n\n".join(parts)

    def _joint_settings(self, action_spec: ActionManagerSpec) -> dict[str, str]:
        """The actuator settings to show for an action manager's joints, and what each one is."""
        configured = {
            name
            for actuator in self.manifest.actuators
            for name in actuator.values
            if set(actuator.joint_names) & set(action_spec.joint_names)
        }
        # A custom action manager can use any of the settings
        known = JOINT_SETTINGS.get(action_spec.deploy_type, POSITION_SETTINGS)
        return {name: meaning for name, meaning in known.items() if name in configured}

    def _motor_settings_advice(self, action_spec: ActionManagerSpec) -> str:
        """What to set the motor controllers to, or an empty string if there's nothing to set."""
        names = [
            name for name in self._joint_settings(action_spec) if name != "default_pos"
        ]
        if not names:
            return ""
        *others, last = [f"`{name}`" for name in names]
        listed = f"{', '.join(others)} and {last}" if others else last
        advice = (
            f"Set your motor controllers to the same {listed}, because the policy learned how "
            f"the joints respond with them. Check the units your controller uses first."
        )
        joint_names = set(action_spec.joint_names)
        randomized = {
            name
            for actuator in self.manifest.actuators
            for name in actuator.randomized
            if not joint_names.isdisjoint(actuator.joint_names)
        }
        varied = ", ".join(f"`{name}`" for name in names if name in randomized)
        if varied:
            advice += f" Training varied {varied} around the values above."
        return advice

    @staticmethod
    def _aligned(rows: list[list[str]]) -> str:
        """Rows of text, with spaces between the columns so they line up."""
        widths = [
            max(len(cell) for cell in column) for column in zip(*rows, strict=True)
        ]
        lines = []
        for row in rows:
            cells = [cell.ljust(width) for cell, width in zip(row, widths, strict=True)]
            lines.append("   ".join(cells).rstrip())
        return "\n".join(lines)

    @staticmethod
    def _wrapped(text: str, bullet: str = "") -> str:
        """A paragraph or list item of the README, wrapped so it's easy to read as plain text."""
        return textwrap.fill(
            text,
            README_LINE_LENGTH,
            initial_indent=bullet,
            subsequent_indent=" " * len(bullet),
            break_long_words=False,
            break_on_hyphens=False,
        )

    def _actuator_value(self, joint: str, name: str) -> str:
        """One actuator setting of a joint, or an empty string if nothing sets it."""
        for actuator in self.manifest.actuators:
            is_set = joint in actuator.joint_names and name in actuator.values
            if is_set:
                value = actuator.values[name][actuator.joint_names.index(joint)]
                return "no limit" if value is None else f"{value:g}"
        return ""

    def _first_run_steps(self) -> str:
        """The numbered steps of the first run."""
        steps = [
            "Put the robot on a stand or in a harness, with its feet or wheels off the ground."
        ]
        has_default_pose = any(
            "default_pos" in self._joint_settings(spec)
            for spec in self.manifest.actions
        )
        if has_default_pose:
            steps.append(
                "Slowly move the joints to the `default_pos` values above. The policy expects to "
                "start near them, and the robot can jump if it starts far away."
            )
        steps.append("Keep a hand on the power switch.")
        steps.append(
            "Start the program with `python run.py`, and press Ctrl-C to stop it."
        )
        items = [
            self._wrapped(step, bullet=f"{number}. ")
            for number, step in enumerate(steps, start=1)
        ]
        return "\n".join(items)
