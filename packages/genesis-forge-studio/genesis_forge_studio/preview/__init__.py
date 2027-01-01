"""
Previews of a spec, built by Genesis in other processes.

Genesis is slow to start and keeps global state, so it never runs in the server. One worker
process starts with the first preview and stays up, answering one request at a time. A slow
request reports its stages before its reply, and the studio shows them while it waits. These are
the kinds of request:

- ``robot``: the robot as a GLB with a node per link, built at the origin, plus its link tree
  and joints.
- ``pose``: where every link of that robot is with its base and joints set, and its lowest
  point. The worker keeps the robot it built last, so this takes a millisecond.
- ``rays``: the rays of a raycaster pattern, in the sensor's frame.
- ``try``: one of your MDP functions, run on the spec's environment with the robot posed. The
  environment is kept, and your module imported afresh each time, so trying a change is quick.

The worker's code is in ``worker.py``, which passes each request to ``robot.py`` or
``try_function.py``.

Checking a spec builds the whole environment with the spec's own imports, which a long-lived
process would keep stale copies of, so each check runs in a fresh process::

    python -m genesis_forge_studio.preview --check spec.json
"""

from .previewer import Previewer, PreviewError

__all__ = ["PreviewError", "Previewer"]
