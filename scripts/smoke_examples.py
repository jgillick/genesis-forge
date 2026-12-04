"""
Smoke test the examples: train each one for a single iteration, with a few environments,
on the CPU. This catches an example that a code change has broken (a renamed param, a
changed manager API), not one that has stopped learning well.

    uv run python scripts/smoke_examples.py                 # every example
    uv run python scripts/smoke_examples.py basic contacts  # only these

Each example has its own venv holding a non-editable copy of genesis-forge, so the repo's
packages are put on PYTHONPATH to test the code in this checkout instead.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"

# Logs go to examples/<name>/logs/<EXPERIMENT>, which train.py clears before each run
EXPERIMENT = "smoke"

# The shortest run each train.py allows. Most take a number of training iterations.
DEFAULT_ARGS = ["--max_iterations", "1"]
EXAMPLE_ARGS = {
    "multi_agent_rl": ["--timesteps", "32"],
}

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("examples", nargs="*", help="Example names. Defaults to all.")
parser.add_argument("-n", "--num_envs", type=int, default=16)
parser.add_argument("--timeout", type=int, default=900, help="Seconds, per example")
parser.add_argument("--keep-logs", action="store_true")
args = parser.parse_args()

names = args.examples or sorted(
    path.parent.name for path in EXAMPLES.glob("*/train.py")
)
unknown = [name for name in names if not (EXAMPLES / name / "train.py").exists()]
if unknown:
    sys.exit(f"No train.py found for: {', '.join(unknown)}")

env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join(
    [
        str(REPO / "packages" / "genesis-forge"),
        str(REPO / "packages" / "genesis-forge-runtime"),
        env.get("PYTHONPATH", ""),
    ]
)

failed = []
for name in names:
    example_dir = EXAMPLES / name
    cmd = [
        # --frozen keeps uv from rewriting the example's uv.lock
        "uv", "run", "--frozen", "--directory", str(example_dir), "python", "train.py",
        "--num_envs", str(args.num_envs),
        "--device", "cpu",
        "--exp_name", EXPERIMENT,
        *EXAMPLE_ARGS.get(name, DEFAULT_ARGS),
    ]  # fmt: skip

    print(f"{name} ... ", end="", flush=True)
    start = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=args.timeout,
        )
        ok, output = result.returncode == 0, result.stdout
    except subprocess.TimeoutExpired as e:
        ok = False
        output = e.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        output += f"\nTimed out after {args.timeout} seconds"
    elapsed = time.monotonic() - start

    print(f"{'ok' if ok else 'FAILED'} ({elapsed:.0f}s)")
    if not ok:
        failed.append(name)
        # The traceback is at the end of the output
        print("\n".join(f"    {line}" for line in output.splitlines()[-40:]))

    if not args.keep_logs:
        shutil.rmtree(example_dir / "logs" / EXPERIMENT, ignore_errors=True)

print()
if failed:
    sys.exit(f"{len(failed)} of {len(names)} examples failed: {', '.join(failed)}")
print(f"All {len(names)} examples ran.")
