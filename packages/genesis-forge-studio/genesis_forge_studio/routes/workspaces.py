"""The workspace: which one is open, switching to another, and browsing folders to find one."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..folder_dialog import NoFolderDialog, choose_folder
from ..studio import StudioDep
from ..workspace import SKIP_DIRS

router = APIRouter(prefix="/api")


class OpenWorkspaceRequest(BaseModel):
    path: str = Field(min_length=1)
    #: Make the folder if it isn't there
    create: bool = False


class TrustRequest(BaseModel):
    #: The workspace the person was asked about
    path: str = Field(min_length=1)


@router.get("/workspace")
def get_workspace(studio: StudioDep):
    return studio.workspace_info()


@router.post("/workspace")
async def open_workspace(studio: StudioDep, body: OpenWorkspaceRequest):
    await studio.open_workspace(Path(body.path), body.create)
    return studio.workspace_info()


@router.post("/workspace/trust")
def trust_workspace(studio: StudioDep, body: TrustRequest):
    """Let the studio run the workspace's code. See :meth:`Studio.require_trust`."""
    studio.trust_workspace(body.path)
    return studio.workspace_info()


@router.post("/workspace/choose")
async def choose_workspace(studio: StudioDep):
    """
    Ask for a folder with the system's own dialog, on the computer the studio runs on, and
    return its path, or none if the dialog was cancelled. It doesn't open the folder.
    """
    current = studio.workspace_info()["workspace"]
    start = Path(current) if current else Path.home()
    try:
        # It waits for the person, so it's kept off the event loop
        path = await asyncio.to_thread(choose_folder, "Pick a workspace folder", start)
    except NoFolderDialog as e:
        raise HTTPException(501, f"Couldn't open a folder dialog: {e}") from None
    return {"path": str(path) if path else None}


@router.get("/folders")
def folders(studio: StudioDep, path: str | None = None):
    """A folder's subfolders, to pick a workspace from. The open workspace's, or home, by default."""
    if path:
        folder = Path(path).expanduser().resolve()
    else:
        current = studio.workspace_info()["workspace"]
        folder = Path(current) if current else Path.home()
    try:
        children = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    except OSError as e:
        raise HTTPException(400, f"Couldn't open {folder}: {e.strerror}") from None
    return {
        "path": str(folder),
        "parent": str(folder.parent) if folder.parent != folder else None,
        "home": str(Path.home()),
        "folders": [
            child.name
            for child in children
            if child.is_dir()
            and not child.name.startswith(".")
            and child.name not in SKIP_DIRS
        ],
    }
