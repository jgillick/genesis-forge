"""TensorBoard, started when it's first opened and served through the studio at ``/tensorboard/``."""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Collection, Iterable
from pathlib import Path

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from .files import NEUTRAL_FOLDER

PATH_PREFIX = "/tensorboard"

# How long TensorBoard gets to start answering
START_TIMEOUT_SEC = 60
# How long to wait before asking a starting TensorBoard again
START_RETRY_SEC = 0.5
# How long TensorBoard gets to answer one request
REQUEST_TIMEOUT_SEC = 60
# How often TensorBoard looks for new events
RELOAD_INTERVAL_SEC = 10
# How much of TensorBoard's own output to show when it can't start
MAX_ERROR_CHARS = 2000

# Headers that describe one connection. A proxy has two, one on each side, so it must not pass
# these from one to the other.
CONNECTION_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "content-encoding",
}


class TensorBoardProxy:
    """
    Runs TensorBoard on a free local port and forwards requests to it.

    TensorBoard is given ``--path_prefix /tensorboard``, so the pages it serves link back
    through the proxy rather than to its own port.

    Args:
        log_roots: The folders of runs to show, by the name TensorBoard lists them under.
            It's called again each time TensorBoard's page is opened, which restarts it if
            they've changed.
    """

    def __init__(self, log_roots: Callable[[], dict[str, Path]]):
        self.log_roots = log_roots
        #: The folders the running TensorBoard was started with
        self._roots: dict[str, Path] = {}
        self.port: int | None = None
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._starting = asyncio.Lock()
        #: Holds TensorBoard's error output, which says why it couldn't start
        self._errors = tempfile.TemporaryFile()

    async def ensure_started(self, reload_roots: bool = False) -> None:
        """
        Start TensorBoard if it isn't running, and wait until it answers.

        Args:
            reload_roots: Restart a running TensorBoard if the folders of runs have changed.

        Raises:
            RuntimeError: If TensorBoard exits while starting, or takes too long.
        """
        async with self._starting:
            is_running = self._is_running()
            if is_running and not reload_roots:
                return
            roots = self.log_roots()
            if is_running:
                if roots == self._roots:
                    return
                # An experiment was added or removed since TensorBoard started
                self._process.terminate()
            await self._launch(roots)
            await self._wait_until_ready()

    def _is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @staticmethod
    def logdir_spec(log_roots: dict[str, Path]) -> str:
        """TensorBoard's ``--logdir_spec``: each folder of runs under its own name."""
        return ",".join(f"{name}:{path}" for name, path in sorted(log_roots.items()))

    async def _launch(self, roots: dict[str, Path]) -> None:
        """Start a TensorBoard process for these folders, and a client that sends to its port."""
        self._roots = roots
        for path in roots.values():
            path.mkdir(parents=True, exist_ok=True)
        self.port = self._free_port()
        self._process = subprocess.Popen(
            [
                sys.executable, "-m", "tensorboard.main",
                "--logdir_spec", self.logdir_spec(roots),
                "--path_prefix", PATH_PREFIX,
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--reload_interval", str(RELOAD_INTERVAL_SEC),
            ],
            cwd=NEUTRAL_FOLDER,
            stdout=subprocess.DEVNULL,
            stderr=self._errors,
        )  # fmt: skip
        if self._client is not None:
            await self._client.aclose()
        self._client = httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{self.port}", timeout=REQUEST_TIMEOUT_SEC
        )

    async def _wait_until_ready(self) -> None:
        """Ask the new TensorBoard for its page until it answers."""
        assert self._process is not None and self._client is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + START_TIMEOUT_SEC
        time_left = START_TIMEOUT_SEC
        while time_left > 0:
            exit_code = self._process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"TensorBoard exited while starting:\n{self._last_errors()}"
                )
            try:
                await self._client.get(f"{PATH_PREFIX}/")
                return
            except httpx.TransportError:
                await asyncio.sleep(START_RETRY_SEC)
            time_left = deadline - loop.time()
        # Stop TensorBoard and forget the process, so the next request starts a new one
        self._process.terminate()
        self._process = None
        raise RuntimeError(
            f"TensorBoard didn't start in {START_TIMEOUT_SEC} seconds; reload to try again"
        )

    def _last_errors(self) -> str:
        self._errors.seek(0)
        errors = self._errors.read().decode(errors="replace")
        return errors[-MAX_ERROR_CHARS:]

    async def forward(self, request: Request, path: str) -> Response:
        """
        Pass a request on to TensorBoard, and stream its answer back.

        Args:
            request: The request the studio received.
            path: Its path after ``/tensorboard/``. It's empty for TensorBoard's page itself.
        """
        try:
            # Only opening the page looks for new experiments, not each request it makes
            await self.ensure_started(reload_roots=not path)
        except RuntimeError as error:
            return Response(str(error), status_code=502)
        assert self._client is not None
        upstream = self._client.build_request(
            request.method,
            f"{PATH_PREFIX}/{path}",
            params=request.query_params,
            headers=self._without(
                request.headers.items(), CONNECTION_HEADERS | {"host"}
            ),
            content=await request.body(),
        )
        try:
            response = await self._client.send(upstream, stream=True)
        except httpx.TransportError as error:
            return Response(f"TensorBoard didn't answer: {error}", status_code=502)
        # aiter_bytes decodes any gzip, which is why content-encoding isn't passed along
        return StreamingResponse(
            response.aiter_bytes(),
            status_code=response.status_code,
            headers=self._without(response.headers.items(), CONNECTION_HEADERS),
            background=BackgroundTask(response.aclose),
        )

    @staticmethod
    def _without(
        headers: Iterable[tuple[str, str]], left_out: Collection[str]
    ) -> dict[str, str]:
        """The headers except the ones named in ``left_out``, which are in lower case."""
        return {name: value for name, value in headers if name.lower() not in left_out}

    async def shutdown(self) -> None:
        is_running = self._is_running()
        if is_running:
            self._process.terminate()
        if self._client is not None:
            await self._client.aclose()

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as probe:
            # Port 0 asks the system to pick a free one
            probe.bind(("127.0.0.1", 0))
            _, port = probe.getsockname()
            return port
