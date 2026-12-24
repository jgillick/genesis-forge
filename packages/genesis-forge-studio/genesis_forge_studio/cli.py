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

DEFAULT_PORT = 8765
# The --host values that serve the studio on every address this computer has
ALL_ADDRESSES = ("0.0.0.0", "::")
# How long the server gets to start before the browser opens its page
BROWSER_DELAY_SEC = 1.0


def main() -> None:
    parser = _argument_parser()
    args = parser.parse_args()
    _exit_if_port_is_taken(parser, args.host, args.port)

    # Imported here, so --help doesn't wait for the server's imports
    from .server import LOOPBACK_HOSTS, create_app, serve

    settings = Settings()
    root = args.workspace or settings.workspace
    workspace = None
    if root is not None:
        workspace = _open_workspace(parser, root)
        settings.opened(workspace.root)

    served_everywhere = args.host in ALL_ADDRESSES
    allowed_hosts = [*LOOPBACK_HOSTS, args.host, *args.allow_host]
    if served_everywhere:
        allowed_hosts += _network_names()
    if args.host not in LOOPBACK_HOSTS:
        print(
            f"Warning: the studio is served on {args.host}, with no login. Anyone who "
            "can reach it can run code on this computer."
        )

    url = _studio_url(args.host, args.port)
    if workspace is None:
        workspace_note = "pick a workspace in the browser"
    else:
        workspace_note = f"workspace {workspace.root}"
    print(f"Genesis Forge Studio: {url}  ({workspace_note})")
    if not args.no_browser:
        threading.Timer(BROWSER_DELAY_SEC, webbrowser.open, args=[url]).start()
    app = create_app(workspace, allowed_hosts, settings, served_everywhere)
    serve(app, args.host, args.port)


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gf-studio",
        description="Build, train and watch your robot learn, all in one place.",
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
    parser.add_argument("-p", "--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--no-browser", action="store_true", help="Don't open the browser."
    )
    return parser


def _network_names() -> list[str]:
    """The names other computers on a home network reach this one by."""
    hostname = socket.gethostname()
    # Besides the plain name, there's the same name with .local on the end
    return [hostname, f"{hostname.removesuffix('.local')}.local"]


def _studio_url(host: str, port: int) -> str:
    """The address to open the studio at on this computer."""
    if host in ALL_ADDRESSES:
        # These mean "every address" to a server, and aren't an address to open
        host = "localhost"
    elif ":" in host:
        # In a URL, an IPv6 address goes in brackets, to tell its colons from the port's
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _exit_if_port_is_taken(
    parser: argparse.ArgumentParser, host: str, port: int
) -> None:
    """
    Exit with advice if another program has the port. Without this check, the browser would open
    and show that program's page.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        socket.create_server((host, port), family=family).close()
    except OSError as error:
        # The server reports any other problem with the address when it starts
        if error.errno == errno.EADDRINUSE:
            parser.exit(
                1,
                f"Port {port} is already in use, by another app or another copy of the "
                "studio. If it's the studio, use that one. Otherwise, pick a different port "
                f"with --port, like --port {port + 1}.\n",
            )


def _open_workspace(parser: argparse.ArgumentParser, root: Path) -> Workspace:
    """The workspace in ``root``. Exits with a message if the studio can't use the folder."""
    is_folder = root.is_dir()
    if not is_folder:
        parser.error(f"{root} isn't a folder")
    workspace = Workspace.open(root)
    # The studio takes the lock itself when it starts. Take it and let go here first, so a
    # problem is reported in one line instead of a traceback.
    lock = WorkspaceLock(workspace.state_dir)
    try:
        lock.acquire()
    except WorkspaceInUseError as error:
        parser.exit(1, f"{error}. Use that one, or pick another folder with -w.\n")
    except OSError as error:
        parser.exit(1, f"Couldn't write to {workspace.root}: {error.strerror}\n")
    lock.release()
    return workspace


if __name__ == "__main__":
    main()
