"""Starting processes, and stopping one along with everything it started, on any system."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from typing import Any

from .windows_job import WindowsJob

# Windows's CREATE_SUSPENDED, which subprocess has no name for
CREATE_SUSPENDED = 0x4


def python_env() -> dict[str, str]:
    """The environment variables for a Python process whose output the studio reads."""
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        # Windows would use an old encoding, which can't write the emoji that Genesis logs
        "PYTHONIOENCODING": "utf-8",
    }


def detached_options() -> dict[str, Any]:
    """``Popen`` options for a process that goes on after the studio, or its terminal, closes."""
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        return {"creationflags": flags}
    return {"start_new_session": True}


class ProcessTree:
    """
    A process and everything it starts, which can outlive it.

    Args:
        process: The process, started by :meth:`start`.
    """

    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self._job: WindowsJob | None = None
        if sys.platform == "win32":
            try:
                self._job = WindowsJob(process.pid)
            except OSError:
                process.kill()
                raise

    @classmethod
    async def start(cls, *command: str, **options: Any) -> ProcessTree:
        """
        Start a command, out of reach of Ctrl+C in the studio's terminal. The studio stops it.

        Args:
            command: The program and its arguments.
            options: As for ``asyncio.create_subprocess_exec``.
        """
        if sys.platform == "win32":
            # Suspended, so it can't start anything before it's in the job
            options["creationflags"] = subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED
        else:
            # Its own process group, whose id is the process's
            options["start_new_session"] = True
        process = await asyncio.create_subprocess_exec(*command, **options)
        return cls(process)

    def stop(self) -> None:
        """Ask all of it to exit. Windows has no way to ask, so there it's ended right away."""
        if sys.platform == "win32":
            self.kill()
        else:
            self._signal(signal.SIGTERM)

    def kill(self) -> None:
        """End all of it right away. Does nothing if it has all exited."""
        if self._job is not None:
            self._job.end()
        elif sys.platform != "win32":
            self._signal(signal.SIGKILL)

    def _signal(self, signal_number: signal.Signals) -> None:
        try:
            os.killpg(self.process.pid, signal_number)
        except (ProcessLookupError, PermissionError):
            # Everything has exited. macOS reports that as "not permitted".
            pass
