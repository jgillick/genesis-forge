"""
Run all the examples to completion, using their default arguments.
This will replace the logs for each example with a fresh run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"

parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
parser.add_argument("examples", nargs="*", help="Example names. Defaults to all.")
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
# env.setdefault("GS_ENABLE_ZEROCOPY", "0")

failed = []
for name in names:
    example_dir = EXAMPLES / name

    # Clear the logs directory
    if not args.keep_logs:
        shutil.rmtree(example_dir / "logs", ignore_errors=True)

    # The train command
    cmd = [
        # --frozen keeps uv from rewriting the example's uv.lock
        "uv", "run", "--frozen", "--directory", str(example_dir), "python", "train.py", "--device", "gpu",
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
        )
        ok, output = result.returncode == 0, result.stdout
    except Exception as e:
        ok = False
        output = e.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
    elapsed = time.monotonic() - start

    print(f"{'ok' if ok else 'FAILED'} ({dt.timedelta(seconds=elapsed)})")
    if not ok:
        failed.append(name)
        # The traceback is at the end of the output
        print("\n".join(f"    {line}" for line in output.splitlines()[-40:]))

print()
if failed:
    sys.exit(f"{len(failed)} of {len(names)} examples failed: {', '.join(failed)}")
print(f"All {len(names)} examples ran.")
