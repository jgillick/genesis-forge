"""Your own functions, in modules next to the spec: editing them, and trying one out."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..code import CodeError, CodeFiles, error_report
from ..studio import Studio, StudioDep

router = APIRouter(prefix="/api/code")


class CodeRequest(BaseModel):
    source: str


class TryRequest(BaseModel):
    experiment_id: str
    #: The spec as edited, which may not be saved yet
    spec: dict[str, Any]
    #: The function to try, as ``{"$fn": ..., "args": ...}``
    fn: dict[str, Any]
    #: The robot's pose, as the builder has it: positions by joint name
    joints: dict[str, float]


def _files(studio: Studio, experiment: str) -> CodeFiles:
    return CodeFiles(studio.spec_folder(experiment))


@router.get("")
def list_code(studio: StudioDep, experiment: str):
    return {"modules": _files(studio, experiment).modules()}


@router.post("/try")
async def try_function(studio: StudioDep, body: TryRequest):
    """Run a function on the robot as it's posed, in the preview worker."""
    folder = studio.spec_folder(body.experiment_id)
    return await studio.previewer.try_function(body.spec, folder, body.fn, body.joints)


@router.get("/{module}")
def get_code(studio: StudioDep, experiment: str, module: str):
    try:
        return {"module": module, "source": _files(studio, experiment).read(module)}
    except CodeError as e:
        raise HTTPException(400, str(e)) from None


@router.put("/{module}")
def save_code(studio: StudioDep, experiment: str, module: str, body: CodeRequest):
    """
    Save a module and import it again, reporting the error it raises, if it does, and the
    functions in it.
    """
    files = _files(studio, experiment)
    try:
        files.write(module, body.source)
    except CodeError as e:
        raise HTTPException(400, str(e)) from None
    studio.forget_code(files.folder)
    try:
        catalog = studio.registry([module], experiment)
    except Exception as e:  # your code can fail any way at all
        # A failed import is reported as a SpecError; what failed is the cause
        return {
            "error": error_report(e.__cause__ or e, files.path(module)),
            "functions": {},
        }
    return {
        "error": None,
        "functions": {
            name: info.category
            for name, info in catalog.functions.items()
            if name.startswith(f"{module}.")
        },
    }
