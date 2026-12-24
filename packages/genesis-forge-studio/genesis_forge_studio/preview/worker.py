"""The preview worker: one process that keeps Genesis running and answers the studio's requests."""

from __future__ import annotations

import json
import sys

import genesis as gs

from .robot import export_robot, pattern_rays, pose_robot
from .stages import send
from .try_function import try_function

# The function that answers each kind of request
HANDLERS = {
    "robot": export_robot,
    "pose": pose_robot,
    "rays": pattern_rays,
    "try": try_function,
}


def serve() -> None:
    """
    Answer the studio's requests until stdin closes. Each request is a line of JSON on stdin, and
    its stages and its reply are lines of JSON, written with ``stages.send``.
    """
    gs.init(backend=gs.cpu, logging_level="warning")
    for line in sys.stdin:
        request = json.loads(line)
        try:
            handler = HANDLERS[request["kind"]]
            reply = {"ok": True, "result": handler(**request["args"])}
        except (Exception, SystemExit) as error:
            # Report the error to the studio, and go on to the next request
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        send(reply)
