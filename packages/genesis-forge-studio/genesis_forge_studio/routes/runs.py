"""Experiments, their training runs, and what the runs log: output, metrics and videos."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..deploy import DeployContents
from ..metrics import group_tags, list_videos, training_tags
from ..runs import Device
from ..studio import StudioDep

# How often the event stream checks a run for changes
EVENT_INTERVAL_SEC = 1.0
# How often the event stream sends a comment when nothing changes, so nothing between the studio
# and the browser closes the connection for being idle
KEEPALIVE_SEC = 15.0

# The files an export makes: a bundle, and a starter kit
EXPORT_SUFFIXES = (".gfb", ".zip")

router = APIRouter(prefix="/api")


class RunRequest(BaseModel):
    experiment_id: str
    num_envs: int = Field(gt=0)
    max_iterations: int = Field(gt=0)
    device: Device = "gpu"


class DeployRequest(BaseModel):
    checkpoint: str
    contents: DeployContents


@router.get("/experiments")
def experiments(studio: StudioDep):
    return studio.experiments_info()


@router.get("/runs")
def list_runs(studio: StudioDep, experiment: str | None = None):
    return [run.to_dict() for run in studio.runs.list_runs(experiment)]


# This is async, like the event stream below, because the run queue and log buffers may only be
# used from the event loop
@router.post("/runs")
async def create_run(studio: StudioDep, body: RunRequest):
    run = studio.start_run(
        body.experiment_id, body.num_envs, body.max_iterations, body.device
    )
    return run.to_dict()


@router.get("/runs/{run_id}")
def run_detail(studio: StudioDep, run_id: str):
    return studio.run(run_id).to_dict()


@router.get("/runs/{run_id}/trained-with")
def run_trained_with(studio: StudioDep, run_id: str):
    return studio.run(run_id).trained_with()


@router.post("/runs/{run_id}/stop")
async def stop_run(studio: StudioDep, run_id: str):
    run = studio.run(run_id)
    await studio.runs.stop(run.id)
    return run.to_dict()


@router.post("/runs/{run_id}/resume")
async def resume_run(studio: StudioDep, run_id: str):
    return studio.resume_run(run_id).to_dict()


@router.post("/runs/{run_id}/deploy")
async def deploy_run(studio: StudioDep, run_id: str, body: DeployRequest):
    """Export a checkpoint for a robot. The file is then ready to download, below."""
    return await studio.deploy_run(run_id, body.checkpoint, body.contents)


@router.get("/runs/{run_id}/deploy/{checkpoint}/{name}")
def deployed_file(studio: StudioDep, run_id: str, checkpoint: str, name: str):
    folder = studio.deployer.export_dir(studio.run(run_id), checkpoint).resolve()
    path = (folder / name).resolve()
    # Only serve the files an export makes, which are directly in the checkpoint's folder
    is_export = path.parent == folder and path.suffix in EXPORT_SUFFIXES
    if not is_export or not path.is_file():
        raise HTTPException(404, f"no export '{name}'")
    return FileResponse(path, filename=path.name)


@router.get("/runs/{run_id}/events")
async def run_events(
    studio: StudioDep, run_id: str, request: Request, log_after: int = 0
):
    """
    A server-sent event stream of the run's changes: ``run`` when its status or progress
    changes, ``log`` with new output lines, and ``video`` when a new video is saved.
    """
    run = studio.run(run_id)
    log = studio.runs.log(run.id)

    async def stream():
        # What the page has been sent so far
        sent_state = None
        sent_video = None
        sent_lines = log_after
        idle_sec = 0.0
        while not studio.closing:
            disconnected = await request.is_disconnected()
            if disconnected:
                return
            events = []
            state = run.to_dict()
            if state != sent_state:
                events.append(("run", state))
                sent_state = state
            lines, sent_lines = log.since(sent_lines)
            if lines:
                events.append(("log", {"lines": lines, "count": sent_lines}))
            videos = await asyncio.to_thread(list_videos, Path(run.log_dir))
            newest_video = videos[0] if videos else None
            if newest_video is not None and newest_video["name"] != sent_video:
                events.append(("video", newest_video))
                sent_video = newest_video["name"]
            for name, data in events:
                yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
            if events:
                idle_sec = 0.0
            else:
                idle_sec += EVENT_INTERVAL_SEC
                if idle_sec >= KEEPALIVE_SEC:
                    idle_sec = 0.0
                    yield ": keepalive\n\n"
            await asyncio.sleep(EVENT_INTERVAL_SEC)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/runs/{run_id}/tags")
def run_tags(studio: StudioDep, run_id: str):
    tags = studio.reader(studio.run(run_id)).tags()
    return {"training": training_tags(tags), "groups": group_tags(tags)}


@router.get("/runs/{run_id}/scalars")
def run_scalars(
    studio: StudioDep,
    run_id: str,
    tags: Annotated[list[str] | None, Query()] = None,
    since_step: int = -1,
):
    return studio.reader(studio.run(run_id)).scalars(tags, since_step)


@router.get("/runs/{run_id}/videos")
def run_videos(studio: StudioDep, run_id: str):
    return list_videos(Path(studio.run(run_id).log_dir))


@router.get("/runs/{run_id}/videos/{name}")
def run_video(studio: StudioDep, run_id: str, name: str):
    folder = (Path(studio.run(run_id).log_dir) / "videos").resolve()
    path = (folder / name).resolve()
    # Only serve .mp4 files that are directly in the run's videos folder
    is_video = path.parent == folder and path.suffix == ".mp4" and path.is_file()
    if not is_video:
        raise HTTPException(404, f"no video '{name}'")
    return FileResponse(path, media_type="video/mp4")
