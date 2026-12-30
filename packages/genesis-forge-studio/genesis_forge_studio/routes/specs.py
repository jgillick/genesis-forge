"""Specs: the catalog they're built from, reading, checking and saving them, and export."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from genesis_forge.spec import SpecError

from ..studio import StudioDep
from ..workspace import complete_spec

router = APIRouter(prefix="/api")


class NewSpecRequest(BaseModel):
    name: str = Field(min_length=1)
    #: "blank", an example's id, or a spec experiment's id. See Workspace.starting_point.
    start_from: str | None = None


class ExportRequest(BaseModel):
    #: Relative to the workspace, unless it's absolute
    folder: str = Field(min_length=1)
    #: Replace the files already there
    overwrite: bool = False


@router.get("/registry")
def get_registry(
    studio: StudioDep,
    imports: Annotated[list[str] | None, Query()] = None,
    experiment: str | None = None,
):
    try:
        return studio.registry(imports or [], experiment).to_dict()
    except HTTPException:
        # There's no such experiment, or its workspace isn't trusted
        raise
    except Exception as error:
        # The modules can raise anything when they're imported
        raise HTTPException(400, f"{type(error).__name__}: {error}") from error


@router.get("/spec")
def get_spec(studio: StudioDep, experiment: str):
    """
    A spec and its revision, with what it leaves out filled in. See :meth:`Studio.read_spec`.
    """
    saved = studio.read_spec(experiment)
    try:
        return {**saved, "spec": complete_spec(saved["spec"])}
    except SpecError as error:
        problem = {
            "message": f"{error.message}. Fix it in {saved['path']}, and it opens here.",
            "where": error.where,
        }
        raise HTTPException(400, problem) from None


@router.put("/spec")
def save_spec(
    studio: StudioDep,
    experiment: str,
    based_on: str,
    spec: Annotated[dict[str, Any], Body()],
):
    """Save a spec, and return its problems. See :meth:`Studio.save_spec`."""
    return studio.save_spec(experiment, spec, based_on)


@router.delete("/spec")
async def delete_spec(studio: StudioDep, experiment: str, with_runs: bool = False):
    """Move a spec to the trash, and its runs if asked. See :meth:`Studio.delete_spec`."""
    return await studio.delete_spec(experiment, with_runs)


@router.post("/spec/validate")
def validate_spec(
    studio: StudioDep,
    spec: Annotated[dict[str, Any], Body()],
    experiment: str | None = None,
):
    return {"errors": studio.spec_errors(spec, experiment)}


@router.post("/spec/check")
async def check_spec(studio: StudioDep, experiment: str):
    """Build the saved spec's environment, to find what only building it shows."""
    return await studio.check_build(experiment)


@router.post("/specs")
def new_spec(studio: StudioDep, body: NewSpecRequest):
    workspace = studio.workspace
    try:
        source = workspace.starting_point(body.start_from)
    except KeyError:
        raise HTTPException(
            404, f"nothing to start from called '{body.start_from}'"
        ) from None
    try:
        return workspace.create_spec(body.name, source).to_dict()
    except (FileExistsError, PermissionError) as error:
        raise HTTPException(409, str(error)) from None


@router.get("/spec/export")
def export_folder(studio: StudioDep, experiment: str):
    """Where the saved spec's code would go by default, and whether that's taken."""
    folder = studio.export_folder(experiment)
    return {"folder": studio.workspace.shown_path(folder), "exists": folder.exists()}


@router.post("/spec/export")
def export_spec(studio: StudioDep, experiment: str, body: ExportRequest):
    """Write the saved spec out as code. See :meth:`Studio.export_spec`."""
    return studio.export_spec(experiment, body.folder, body.overwrite)
