"""Your own functions, in modules next to the spec: editing them, and trying one out."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..code import CodeError
from ..studio import StudioDep

router = APIRouter(prefix="/api/code")


class CodeRequest(BaseModel):
    source: str
    #: The revision that was edited, or None for a new module
    based_on: str | None


class TryRequest(BaseModel):
    experiment_id: str
    #: The spec as edited, which may not be saved yet
    spec: dict[str, Any]
    #: The function to try, as ``{"$fn": ..., "args": ...}``
    fn: dict[str, Any]
    #: The robot's pose, as the builder has it: positions by joint name
    joints: dict[str, float]


@router.get("")
def list_code(studio: StudioDep, experiment: str):
    return {"modules": studio.code_files(experiment).modules()}


@router.post("/try")
async def try_function(studio: StudioDep, body: TryRequest):
    """Run a function on the robot as it's posed, in the preview worker."""
    folder = studio.spec_folder(body.experiment_id)
    return await studio.previewer.try_function(body.spec, folder, body.fn, body.joints)


@router.get("/{module}")
def get_code(studio: StudioDep, experiment: str, module: str):
    try:
        return studio.read_code(experiment, module)
    except CodeError as e:
        raise HTTPException(400, str(e)) from None


@router.put("/{module}")
def save_code(studio: StudioDep, experiment: str, module: str, body: CodeRequest):
    """Save a module and import it again. See :meth:`Studio.save_code`."""
    return studio.save_code(experiment, module, body.source, body.based_on)
