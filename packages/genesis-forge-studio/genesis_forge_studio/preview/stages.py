"""How the preview worker sends its stages and replies to the studio."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Literal, TextIO

# What the worker is doing: loading Genesis, building a robot's scene, writing its meshes, or
# running a function being tried
PreviewStage = Literal["starting", "building", "exporting", "running"]

# The numbers the system knows a process's output streams by
STDOUT = 1
STDERR = 2

# Where the worker writes to the studio, once open_channel has set it
_channel: TextIO | None = None


def open_channel() -> None:
    """
    Keep stdout for messages to the studio. Genesis and its compilers print to stdout too, so
    everything else that's printed goes to stderr from now on.
    """
    global _channel
    _channel = os.fdopen(os.dup(STDOUT), "w", buffering=1)
    os.dup2(STDERR, STDOUT)
    sys.stdout = sys.stderr


def send(message: dict[str, Any]) -> None:
    """Write a message to the studio, as one line of JSON."""
    assert _channel is not None, "open_channel must be called first"
    _channel.write(json.dumps(message) + "\n")


def report_stage(stage: PreviewStage) -> None:
    """Tell the studio what a slow request is doing."""
    send({"stage": stage})
