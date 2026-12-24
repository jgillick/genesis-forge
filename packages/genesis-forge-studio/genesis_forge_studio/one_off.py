"""Running one of the studio's own modules once, in a process of its own."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

# Building an environment compiles Genesis's kernels the first time, which can take minutes
TIMEOUT_SEC = 600
# How much to show of the output of a process that crashed
OUTPUT_LINES = 40


async def run_module(module: str, *args: str, cwd: Path) -> dict:
    """
    Run a module whose last line of output is its result as JSON, and return the result.

    Genesis keeps global state, and Python keeps the modules it has imported. With a process of
    its own, each run starts with neither.

    Args:
        module: The module in this package, like ``export_run``.
        args: The command line arguments.
        cwd: The folder to run in. A spec's files and modules are relative to its own folder.

    Returns:
        The result, or ``{"ok": False, "error": …, "output": …}`` with the end of the output if
        the module didn't get as far as printing one.
    """
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", f"{__package__}.{module}", *args,
        cwd=cwd,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )  # fmt: skip
    try:
        output, _ = await asyncio.wait_for(process.communicate(), TIMEOUT_SEC)
    except asyncio.TimeoutError:
        minutes = TIMEOUT_SEC // 60
        return {"ok": False, "error": f"It took longer than {minutes} minutes"}
    finally:
        # Still running when it timed out, or when the studio is closing
        if process.returncode is None:
            process.kill()
    lines = output.decode(errors="replace").splitlines()
    # The lines before the result are what Genesis logged
    try:
        return json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError):
        return {
            "ok": False,
            "error": f"The process exited with code {process.returncode}",
            "output": "\n".join(lines[-OUTPUT_LINES:]),
        }
