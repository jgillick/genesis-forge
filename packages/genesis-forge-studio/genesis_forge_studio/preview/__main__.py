"""
The processes that run Genesis for the studio. ``--serve`` is the worker that answers preview
requests, and ``--check`` builds a spec's environment once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build previews of a spec with Genesis."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="answer requests on stdin")
    mode.add_argument("--check", type=Path, metavar="SPEC", help="build a spec's env")
    args = parser.parse_args()
    if args.serve:
        from .stages import open_channel

        # Open the channel before importing the worker, so the studio doesn't read anything the
        # worker's libraries print as a reply
        open_channel()
        from .worker import serve

        serve()
    else:
        from .check import check

        print(json.dumps(check(args.check)))


if __name__ == "__main__":
    main()
