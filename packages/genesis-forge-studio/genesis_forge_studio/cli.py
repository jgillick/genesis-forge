"""``gf-studio``: start the studio for a workspace."""

from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path

from .workspace import Workspace, find_repo_root


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gf-studio",
        description="Run and watch Genesis Forge experiments in the browser.",
    )
    parser.add_argument(
        "-w", "--workspace", type=Path, default=Path.cwd(),
        help="The folder to find experiments in and keep studio state in. Defaults to this one.",
    )  # fmt: skip
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("-p", "--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser", action="store_true", help="Don't open the browser."
    )
    args = parser.parse_args()

    # Imported here, so --help doesn't wait for the server's imports
    import uvicorn

    from .server import create_app

    root = args.workspace.resolve()
    extra = []
    repo = find_repo_root(root)
    if repo is not None and (repo / "examples").is_dir():
        extra.append(repo / "examples")
    workspace = Workspace(root, extra)

    url = f"http://{args.host}:{args.port}"
    print(f"Genesis Forge Studio: {url}  (workspace {workspace.root})")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    uvicorn.run(
        create_app(workspace), host=args.host, port=args.port, log_level="warning"
    )


if __name__ == "__main__":
    main()
