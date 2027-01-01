"""Alerting the person when a run finishes or fails, since training can take hours."""

from __future__ import annotations

import logging
import re
import signal
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .notifications import ask_to_notify, notify
from .settings import Settings

if TYPE_CHECKING:
    from .runs import Run

logger = logging.getLogger(__name__)

# The last line of a Python traceback, like "genesis.GenesisException: No link named foot"
ERROR_LINE = re.compile(r"^[\w.]*(Error|Exception|Interrupt|Exit)(:|$)")
# What the studio adds to a run's output
STUDIO_LINE = "[studio] "
STUDIO_ERROR_LINE = f"{STUDIO_LINE}the run failed in the studio: "
# Systems show two to four lines of a notification
MAX_MESSAGE_LENGTH = 200


class Alerts:
    """
    Shows a notification when a run finishes or fails, but not when the person stops it.

    Args:
        settings: Where the person's choice to have alerts is kept.
        is_watching: Whether the person is looking at an experiment's runs, given its id. They
            don't need an alert then.
    """

    def __init__(self, settings: Settings, is_watching: Callable[[str], bool]):
        self.settings = settings
        self.is_watching = is_watching
        #: How many alerts there have been. The studio's window watches this, to ask for
        #: attention in the Dock or taskbar.
        self.count = 0

    def run_started(self) -> None:
        """Have the system ask the person to allow notifications while they're still here."""
        if self.settings.alerts:
            self._in_background(ask_to_notify)

    def run_ended(self, run: Run, output: Sequence[str]) -> None:
        """
        Args:
            run: The run that ended.
            output: The last lines it printed.
        """
        has_result = run.status in ("completed", "failed")
        if not has_result or not self.settings.alerts:
            return
        if self.is_watching(run.experiment_id):
            return
        self.count += 1
        if run.status == "completed":
            self._in_background(notify, f"{run.name} finished", self._summary(run))
        else:
            self._in_background(
                notify, f"{run.name} failed", self._error(output, run.exit_code)
            )

    @staticmethod
    def _summary(run: Run) -> str:
        minutes = round((run.ended_at - run.started_at - run.idle_sec) / 60)
        hours, minutes_left = divmod(minutes, 60)
        if minutes < 1:
            duration = "less than a minute"
        elif hours == 0:
            duration = f"{minutes} min"
        else:
            duration = f"{hours} h {minutes_left} min"
        # Only rsl_rl's output says how many iterations there were
        if run.iteration == 0:
            return f"Trained for {duration}."
        return f"Trained {run.iteration:,} iterations in {duration}."

    @classmethod
    def _error(cls, output: Sequence[str], exit_code: int | None = None) -> str:
        """
        The error in a run's output. If none looks like one, how the system ended it, or else the
        last line.
        """
        # No program can be given text with a null character in it
        shown = [line.replace("\0", "") for line in cls._without_ignored(output)]
        lines = [line.strip() for line in shown if line.strip()]
        last_line = ""
        for line in reversed(lines):
            if line.startswith(STUDIO_ERROR_LINE):
                last_line = line.removeprefix(STUDIO_ERROR_LINE)
                break
            if line.startswith(STUDIO_LINE):
                continue
            if ERROR_LINE.match(line):
                last_line = line
                break
            last_line = last_line or line
        else:
            # No line is an error, and the last one is probably just training's progress
            last_line = cls._killed_by(exit_code) or last_line
        if len(last_line) > MAX_MESSAGE_LENGTH:
            last_line = f"{last_line[: MAX_MESSAGE_LENGTH - 1]}…"
        return last_line or "It stopped without printing anything."

    @staticmethod
    def _killed_by(exit_code: int | None) -> str | None:
        """What ended a run that didn't exit by itself, or None if it did."""
        if exit_code is None:
            return None
        # uv exits with 128 more than the signal that ended the training it started
        number = -exit_code if exit_code < 0 else exit_code - 128
        try:
            name = signal.Signals(number).name
        except ValueError:
            return None
        if name == "SIGKILL":
            return "The system killed it, which often means it ran out of memory."
        return f"The system ended it ({name})."

    @staticmethod
    def _without_ignored(output: Sequence[str]) -> list[str]:
        """
        Leave out the errors that Python ignored, with their tracebacks. It often prints some as it
        exits, after the error that ended the run.
        """
        kept = []
        is_ignored = False
        for line in output:
            if line.startswith("Exception ignored"):
                is_ignored = True
            elif not is_ignored or line.startswith(STUDIO_LINE):
                is_ignored = False
                kept.append(line)
            elif line.strip() and not line.startswith((" ", "Traceback ")):
                # The error itself, which ends its traceback
                is_ignored = False
        return kept

    @staticmethod
    def _in_background(show: Callable[..., None], *arguments: str) -> None:
        """Show something without holding up the next run, or the studio quitting."""

        def run() -> None:
            try:
                show(*arguments)
            except Exception as error:
                # A notification is never worth more than a line in the log
                logger.warning("Couldn't show a notification: %s", error)

        threading.Thread(target=run, daemon=True).start()
