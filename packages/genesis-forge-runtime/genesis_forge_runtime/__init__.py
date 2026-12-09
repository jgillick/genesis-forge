"""Simulation-free runtime for deploying Genesis Forge policies to real robots.

This package reproduces the observation-assembly and action-processing pipelines
from training, reading them out of a bundle exported by ``genesis_forge``. It
depends on **numpy only** -- importing anything here must never pull in torch or
the Genesis simulator, so it installs on a Raspberry Pi or Jetson.

Typical robot-side use::

    from genesis_forge_runtime import load_bundle

    bundle = load_bundle("./go2_walk")
    print(bundle.describe())          # what to wire up

    observation_assembler = bundle.create_observation_assembler()
    action_processor = bundle.create_action_processor()

    while True:
        obs = observation_assembler.assemble({
            "robot_ang_vel": gyro,
            "actions": action_processor.last_raw_actions_by_manager["action_manager"],
        })
        targets = action_processor.process(policy(obs))
        send_to_motors(targets.by_joint)

The modules behind it, roughly in dependency order:

* `constants` -- the manifest's vocabulary
* `errors` -- every exception raised here
* `serialization` -- JSON to numpy and back
* `observation_schema` /
  `action_schema` -- the two halves of the contract
* `manifest` -- the contract as a whole
* `bundle` -- reading and writing a bundle directory
* `observations` /
  `processors` / `actions`
  -- the runtime itself

**Trust model:** a bundle is trusted input, equivalent to executable code --
loading one may import processor classes it names. Only load bundles you produced.
"""

from importlib.metadata import version

from .action_schema import ActionManagerSpec, ActuatorSpec
from .actions import ActionProcessor, ProcessedActions
from .bundle import Bundle, load_bundle, load_manifest, save_bundle
from .constants import (
    ARCHIVE_SUFFIX,
    EXTRACT_MARKER,
    GOLDEN_FILENAME,
    MANIFEST_FILENAME,
    MIN_SUPPORTED_SCHEMA_VERSION,
    POLICY_DIRNAME,
    SCHEMA_VERSION,
)
from .errors import (
    ActionError,
    BundleError,
    MalformedBundleError,
    ObservationError,
    SchemaVersionError,
)
from .manifest import Manifest, Provenance
from .observation_schema import ObservationEntry, ObservationLayout
from .observations import ObservationAssembler
from .processors import ActionManagerProcessor, AffineProcessor

__version__ = version("genesis-forge-runtime")

__all__ = [
    "ARCHIVE_SUFFIX",
    "ActionError",
    "ActionManagerProcessor",
    "ActionManagerSpec",
    "ActionProcessor",
    "ActuatorSpec",
    "AffineProcessor",
    "Bundle",
    "BundleError",
    "EXTRACT_MARKER",
    "GOLDEN_FILENAME",
    "MANIFEST_FILENAME",
    "MIN_SUPPORTED_SCHEMA_VERSION",
    "MalformedBundleError",
    "Manifest",
    "ObservationAssembler",
    "ObservationEntry",
    "ObservationError",
    "ObservationLayout",
    "POLICY_DIRNAME",
    "ProcessedActions",
    "Provenance",
    "SCHEMA_VERSION",
    "SchemaVersionError",
    "__version__",
    "load_bundle",
    "load_manifest",
    "save_bundle",
]
