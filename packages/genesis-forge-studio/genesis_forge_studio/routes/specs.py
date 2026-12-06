"""Specs: the catalog they're built from, reading, checking and saving them, and export."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Query
from pydantic import BaseModel, Field

from genesis_forge.spec import Spec, SpecError, export

from ..studio import StudioDep
from ..workspace import spec_json

router = APIRouter(prefix="/api")


class NewSpecRequest(BaseModel):
    name: str = Field(min_length=1)
    #: The id of a spec experiment to copy, or none for a robot on a plane
    copy_from: str | None = None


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
    except HTTPException:  # no such experiment, which isn't an import that failed
        raise
    except Exception as e:  # an import that fails can fail any way at all
        raise HTTPException(400, f"{type(e).__name__}: {e}") from e


@router.get("/spec")
def get_spec(studio: StudioDep, experiment: str):
    path = studio.spec_experiment(experiment).path
    return {"path": str(path), "spec": json.loads(path.read_text())}


@router.put("/spec")
def save_spec(
    studio: StudioDep, experiment: str, spec: Annotated[dict[str, Any], Body()]
):
    """
    Save a spec. One that can't be read isn't saved; one with other problems is, since
    it may be half done, and its problems are returned.
    """
    path = studio.spec_experiment(experiment).path
    try:
        Spec.from_dict(spec)
    except SpecError as e:
        raise HTTPException(400, {"message": e.message, "where": e.where}) from None
    tmp = path.with_suffix(".tmp")
    tmp.write_text(spec_json(spec))
    tmp.replace(path)
    return {"errors": studio.spec_errors(spec, experiment)}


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
    return await studio.previewer.check(studio.spec_experiment(experiment).path)


@router.post("/specs")
def new_spec(studio: StudioDep, body: NewSpecRequest):
    source = studio.spec_experiment(body.copy_from).path if body.copy_from else None
    try:
        return studio.workspace.create_spec(body.name, source).to_dict()
    except FileExistsError as e:
        raise HTTPException(409, str(e)) from None


@router.get("/spec/export")
def export_folder(studio: StudioDep, experiment: str):
    """Where the saved spec's code would go by default, and whether that's taken."""
    path = studio.spec_experiment(experiment).path
    name = json.loads(path.read_text()).get("name") or path.stem
    folder = studio.workspace.code_folder(path, str(name))
    return {"folder": studio.workspace.shown_path(folder), "exists": folder.exists()}


@router.post("/spec/export")
def export_spec(studio: StudioDep, experiment: str, body: ExportRequest):
    """
    Write the saved spec out as a project of plain Python, which is then an experiment of
    its own, if it's in a folder the studio looks in.
    """
    workspace = studio.workspace
    path = studio.spec_experiment(experiment).path
    folder = workspace.typed_path(body.folder)
    try:
        spec = Spec.from_file(path)
        catalog = studio.registry(spec.imports, experiment)
        written = export(spec, path, folder, overwrite=body.overwrite, registry=catalog)
    except SpecError as e:
        raise HTTPException(400, str(e)) from None
    except FileExistsError:
        raise HTTPException(
            409, f"{workspace.shown_path(folder)} already has a project in it"
        ) from None
    found = next(
        (
            e.id
            for e in workspace.experiments()
            if e.kind == "code" and e.path.resolve() == folder
        ),
        None,
    )
    return {
        "folder": workspace.shown_path(folder),
        "files": sorted(p.name for p in written),
        "experiment_id": found,
    }
