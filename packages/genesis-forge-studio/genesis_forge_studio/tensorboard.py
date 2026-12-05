"""TensorBoard, started when it's first opened and served through the studio at ``/tensorboard/``."""

from __future__ import annotations

import asyncio
import socket
import subprocess
import sys
from pathlib import Path

import httpx
from fastapi import Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

PATH_PREFIX = "/tensorboard"

# How long TensorBoard gets to start answering
START_TIMEOUT_SEC = 60

# Headers that describe one connection, which the proxy must not pass along
HOP_BY_HOP = {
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


def logdir_spec(log_roots: dict[str, Path]) -> str:
    """TensorBoard's ``--logdir_spec``: each folder of runs under its own name."""
    return ",".join(f"{name}:{path}" for name, path in sorted(log_roots.items()))


class TensorBoardProxy:
    """
    Runs TensorBoard on a free local port and forwards requests to it.

    TensorBoard is given ``--path_prefix /tensorboard``, so the pages it serves link back
    through the proxy rather than to its own port.

    Args:
        log_roots: The folders of runs to show, by the name TensorBoard lists them under.
    """

    def __init__(self, log_roots: dict[str, Path]):
        self.log_roots = log_roots
        self.port: int | None = None
        self._process: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._starting = asyncio.Lock()

    async def ensure_started(self) -> None:
        async with self._starting:
            if self._process is not None and self._process.poll() is None:
                return
            for path in self.log_roots.values():
                path.mkdir(parents=True, exist_ok=True)
            self.port = _free_port()
            self._process = subprocess.Popen(
                [
                    sys.executable, "-m", "tensorboard.main",
                    "--logdir_spec", logdir_spec(self.log_roots),
                    "--path_prefix", PATH_PREFIX,
                    "--host", "127.0.0.1",
                    "--port", str(self.port),
                    "--reload_interval", "10",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )  # fmt: skip
            self._client = httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{self.port}", timeout=60
            )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + START_TIMEOUT_SEC
            while loop.time() < deadline:
                if self._process.poll() is not None:
                    raise RuntimeError("TensorBoard exited while starting")
                try:
                    await self._client.get(f"{PATH_PREFIX}/")
                    return
                except httpx.TransportError:
                    await asyncio.sleep(0.5)
            raise RuntimeError("TensorBoard didn't start in time")

    async def forward(self, request: Request, path: str) -> Response:
        try:
            await self.ensure_started()
        except RuntimeError as e:
            return Response(str(e), status_code=502)
        assert self._client is not None
        upstream = self._client.build_request(
            request.method,
            f"{PATH_PREFIX}/{path}",
            params=request.query_params,
            headers={
                k: v
                for k, v in request.headers.items()
                if k.lower() not in HOP_BY_HOP | {"host"}
            },
            content=await request.body(),
        )
        response = await self._client.send(upstream, stream=True)
        # aiter_bytes decodes any gzip, which is why content-encoding isn't passed along
        return StreamingResponse(
            response.aiter_bytes(),
            status_code=response.status_code,
            headers={
                k: v for k, v in response.headers.items() if k.lower() not in HOP_BY_HOP
            },
            background=BackgroundTask(response.aclose),
        )

    async def shutdown(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
        if self._client is not None:
            await self._client.aclose()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
