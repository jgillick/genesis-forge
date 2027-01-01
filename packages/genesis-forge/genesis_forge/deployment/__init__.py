"""Export a trained Genesis Forge environment for deployment on a real robot.

Training-machine half of the deployment story. It reads the observation and action
pipelines out of a *built* environment, proves the simulation-free runtime
reproduces them exactly, and writes a bundle the robot can load::

    from genesis_forge.deployment import export

    env = MyEnv(num_envs=1)
    env.build()
    export(env, "./go2_walk")

The robot-side half is the separate ``genesis-forge-runtime`` package, which depends
only on numpy so it installs on a Raspberry Pi or Jetson.

The modules behind it:

* `errors` -- every exception raised here
* `provenance` -- where a bundle came from
* `capture` -- reading the contract off managers
* `comparison` -- tolerances and float comparison
* `sampling` -- the inputs parity compares on
* `parity` -- the gate itself
* `exporter` -- ``export()``
* `starter_kit` -- a program for the robot that runs the bundle
"""

from .capture import Capture, capture_environment
from .comparison import PIPELINE_ATOL, PIPELINE_RTOL
from .errors import ExportError, ParityError
from .exporter import export
from .parity import ParityReport, check_parity
from .starter_kit import unmeasured_observations, write_starter_kit

__all__ = [
    "PIPELINE_ATOL",
    "PIPELINE_RTOL",
    "Capture",
    "ExportError",
    "ParityError",
    "ParityReport",
    "capture_environment",
    "check_parity",
    "export",
    "unmeasured_observations",
    "write_starter_kit",
]
