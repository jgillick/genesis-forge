"""Experiments, their training runs, and what the runs log: output, metrics and videos."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..metrics import TRAINING_TAGS, group_tags, list_videos
from ..studio import StudioDep

# How often the event stream checks a run for changes
EVENT_INTERVAL_SEC = 1.0
# A comment is sent this often, so idle connections aren't closed along the way
KEEPALIVE_SEC = 15.0

router = APIRouter(prefix="/api")


class RunRequest(BaseModel):
    experiment_id: str
    num_envs: int = Field(gt=0)
    max_iterations: int = Field(gt=0)
    device: Literal["gpu", "cpu"] = "gpu"


@router.get("/experiments")
def experiments(studio: StudioDep):
    workspace = studio.workspace
    return {
        "workspace": str(workspace.root),
        "experiments": [e.to_dict() for e in workspace.experiments()],
        "examples": workspace.examples(),
    }


@router.get("/runs")
def list_runs(studio: StudioDep, experiment: str | None = None):
    return [run.to_dict() for run in studio.runs.list_runs(experiment)]


# This is async, like the log endpoint below, because the run queue and log buffers may only be
# used from the event loop
@router.post("/runs")
async def create_run(studio: StudioDep, body: RunRequest):
    experiment = studio.experiment(body.experiment_id)
    try:
        run = studio.runs.create(
            experiment, body.num_envs, body.max_iterations, body.device
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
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


@router.get("/runs/{run_id}/log")
async def run_log(
    studio: StudioDep,
    run_id: str,
    after: int = 0,
    limit: Annotated[int, Query(le=5000)] = 500,
):
    lines, count = studio.runs.log(studio.run(run_id).id).since(after, limit)
    return {"lines": lines, "count": count}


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
        last_run = None
        last_video = None
        after = log_after
        idle = 0.0
        while not studio.closing:
            disconnected = await request.is_disconnected()
            if disconnected:
                return
            events = []
            state = run.to_dict()
            if state != last_run:
                events.append(("run", state))
                last_run = state
            lines, after_now = log.since(after)
            if lines:
                events.append(("log", {"lines": lines, "count": after_now}))
            after = after_now
            videos = await asyncio.to_thread(list_videos, Path(run.log_dir))
            if videos and videos[0]["name"] != last_video:
                last_video = videos[0]["name"]
                events.append(("video", videos[0]))
            if events:
                idle = 0.0
                for name, data in events:
                    yield f"event: {name}\ndata: {json.dumps(data)}\n\n"
            else:
                idle += EVENT_INTERVAL_SEC
                if idle >= KEEPALIVE_SEC:
                    idle = 0.0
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
    return {"training": list(TRAINING_TAGS), "groups": group_tags(tags)}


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
    if path.parent != folder or path.suffix != ".mp4" or not path.is_file():
        raise HTTPException(404, f"no video '{name}'")
    return FileResponse(path, media_type="video/mp4")
