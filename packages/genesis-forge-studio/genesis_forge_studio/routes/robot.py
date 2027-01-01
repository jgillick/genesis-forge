"""The spec's robot: picking its file, and previewing it in 3D, posed, with its sensors' rays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..robots import RobotFiles
from ..studio import StudioDep

router = APIRouter(prefix="/api")


class RobotPreviewRequest(BaseModel):
    experiment_id: str
    #: The spec's ``scene.robot``, as edited, which may not be saved yet
    robot: dict[str, Any]


class PoseRequest(RobotPreviewRequest):
    #: Positions by joint name, in radians or metres
    joints: dict[str, float]
    #: Whether these are the spec's default_pos, for every joint
    is_starting_pose: bool = False


class AddRobotRequest(BaseModel):
    experiment_id: str
    #: The id of a robot that comes with the studio
    robot_id: str


class RaysRequest(BaseModel):
    pattern: dict[str, Any]


@router.post("/preview/robot")
async def preview_robot(studio: StudioDep, body: RobotPreviewRequest):
    folder = studio.spec_folder(body.experiment_id)
    key, metadata = await studio.previewer.robot(body.robot, folder)
    return {"key": key, **metadata}


@router.get("/preview/stage")
def preview_stage(studio: StudioDep):
    """What the preview worker is doing, polled while a robot preview is slow to come."""
    previewer = studio.previewer
    return {"stage": previewer.stage, "stage_at": previewer.stage_at}


@router.get("/preview/robot/{key}.glb")
def preview_robot_glb(studio: StudioDep, key: str):
    path = studio.previewer.robot_glb(key)
    if path is None:
        raise HTTPException(404, f"no robot preview '{key}'")
    return FileResponse(path, media_type="model/gltf-binary")


@router.post("/preview/pose")
async def preview_pose(studio: StudioDep, body: PoseRequest):
    folder = studio.spec_folder(body.experiment_id)
    return await studio.previewer.pose(
        body.robot, folder, body.joints, body.is_starting_pose
    )


@router.post("/preview/rays")
async def preview_rays(studio: StudioDep, body: RaysRequest):
    return await studio.previewer.rays(body.pattern)


@router.get("/robots")
def robots(studio: StudioDep, experiment: str):
    """Robots to pick for a spec: Genesis's own, the studio's, and the ones in the workspace."""
    files = RobotFiles(studio.workspace, studio.spec_folder(experiment))
    return files.choices()


@router.post("/robots/bundled")
def add_bundled_robot(studio: StudioDep, body: AddRobotRequest):
    """Copy a robot that comes with the studio into the workspace, for the spec to use."""
    files = RobotFiles(studio.workspace, studio.spec_folder(body.experiment_id))
    try:
        return files.add_bundled(body.robot_id)
    except KeyError as error:
        raise HTTPException(404, error.args[0]) from None
    except PermissionError as error:
        raise HTTPException(409, str(error)) from None


@router.get("/files")
def browse(studio: StudioDep, experiment: str, path: str | None = None):
    """A folder on this computer, to pick a robot file from. The spec's own by default."""
    files = RobotFiles(studio.workspace, studio.spec_folder(experiment))
    try:
        return files.folder(Path(path) if path else None)
    except OSError as error:
        raise HTTPException(400, str(error)) from None
