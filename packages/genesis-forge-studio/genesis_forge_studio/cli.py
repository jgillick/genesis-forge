"""``gf-studio``: start the studio for a workspace."""

from __future__ import annotations

import argparse
import errno
import socket
import threading
import webbrowser
from pathlib import Path

from .files import WorkspaceInUseError, WorkspaceLock
from .settings import Settings
from .workspace import Workspace


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gf-studio",
        description="Run and watch Genesis Forge experiments in the browser.",
    )
    parser.add_argument(
        "-w", "--workspace", type=Path,
        help="The folder to find experiments in and keep studio state in. Defaults to the one "
        "opened last; the first time, the studio asks for one.",
    )  # fmt: skip
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="The address to serve on. The studio has no login and runs code, so anything "
        "other than this computer's own (127.0.0.1) lets anyone who can reach it do that.",
    )  # fmt: skip
    parser.add_argument(
        "--allow-host", action="append", default=[], metavar="NAME",
        help="Another name people reach this computer by, like studio.example.com. Only needed "
        "with --host. Can be given more than once.",
    )  # fmt: skip
    parser.add_argument("-p", "--port", type=int, default=8765)
    parser.add_argument(
        "--no-browser", action="store_true", help="Don't open the browser."
    )
    args = parser.parse_args()

    # Check the port before opening the browser, or the browser could show another app that has
    # the port. The server reports any other problem with the address.
    family = socket.AF_INET6 if ":" in args.host else socket.AF_INET
    try:
        socket.create_server((args.host, args.port), family=family).close()
    except OSError as e:
        if e.errno == errno.EADDRINUSE:
            parser.exit(
                1,
                f"Port {args.port} is already in use, by another app or another copy of the "
                "studio. If it's the studio, use that one. Otherwise, pick a different port "
                f"with --port, like --port {args.port + 1}.\n",
            )

    # Imported here, so --help doesn't wait for the server's imports
    from .server import LOOPBACK_HOSTS, create_app, serve

    settings = Settings()
    root = args.workspace or settings.workspace
    workspace = None
    if root is not None:
        if not root.is_dir():
            parser.error(f"{root} isn't a folder")
        workspace = Workspace.open(root)
        # The studio takes the lock itself when it starts. Try it here first, to say what's
        # wrong in one line.
        lock = WorkspaceLock(workspace.state_dir)
        try:
            lock.acquire()
        except WorkspaceInUseError as error:
            parser.exit(1, f"{error}. Use that one, or pick another folder with -w.\n")
        except OSError as error:
            parser.exit(1, f"Couldn't write to {workspace.root}: {error.strerror}\n")
        lock.release()
        settings.opened(workspace.root)

    allowed_hosts = [*LOOPBACK_HOSTS, args.host, *args.allow_host]
    served_everywhere = args.host in ("0.0.0.0", "::")
    if served_everywhere:
        # On a home network, a computer is also reached by its name with .local on the end
        hostname = socket.gethostname()
        allowed_hosts += [hostname, f"{hostname.removesuffix('.local')}.local"]
    if args.host not in LOOPBACK_HOSTS:
        print(
            f"Warning: the studio is served on {args.host}, with no login. Anyone who "
            "can reach it can run code on this computer."
        )

    url = f"http://{args.host}:{args.port}"
    where = (
        f"workspace {workspace.root}"
        if workspace
        else "pick a workspace in the browser"
    )
    print(f"Genesis Forge Studio: {url}  ({where})")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, args=[url]).start()
    app = create_app(workspace, allowed_hosts, settings, served_everywhere)
    serve(app, args.host, args.port)


if __name__ == "__main__":
    main()
