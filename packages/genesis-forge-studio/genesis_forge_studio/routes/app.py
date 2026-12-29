"""The studio itself: whether it's running, who's using it, and quitting it."""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..running import APP_NAME
from ..studio import StudioDep

router = APIRouter(prefix="/api/app")


class PageRequest(BaseModel):
    unsaved_edits: bool
    #: The experiment whose runs it shows, if it's the window that's in use
    watching: str | None = None


class PageClosedRequest(BaseModel):
    #: Whether the person was told that closing the page stops the run
    warned: bool


class AlertsRequest(BaseModel):
    on: bool


class PageOpeningRequest(BaseModel):
    #: Whether the studio should go on after the page closes
    stays_open: bool


# These are async because the run queue and the lifetime may only be used from the event loop


@router.get("")
async def get_app(studio: StudioDep):
    """What another ``gf-studio`` command asks, to find this one and see what it's doing."""
    # Not workspace_info, which looks at each recent workspace. One on a network drive that's gone
    # would keep the studio from answering, and it would seem to have stopped.
    return {
        "app": APP_NAME,
        "process_id": os.getpid(),
        "workspace": studio.workspace_path,
        "training": studio.has_active_run(),
        "unsaved_edits": studio.lifetime.has_unsaved_edits(),
        "alert_count": studio.alerts.count,
    }


@router.put("/alerts")
async def set_alerts(studio: StudioDep, body: AlertsRequest):
    """Turn the alerts about runs that finish or fail on or off."""
    studio.settings.set_alerts(body.on)
    return {}


@router.post("/quit")
async def quit_app(studio: StudioDep):
    """Quit the studio, which stops its run if one is training."""
    studio.lifetime.quit()
    return {}


@router.post("/opening")
async def page_opening(studio: StudioDep, body: PageOpeningRequest):
    """Another ``gf-studio`` command sends this before it opens a page."""
    if studio.closing:
        raise HTTPException(409, "The studio is quitting")
    studio.lifetime.page_opening(body.stays_open)
    return {}


@router.post("/pages/{page_id}")
async def page_seen(studio: StudioDep, page_id: str, body: PageRequest):
    """Each open page sends this every few seconds."""
    studio.lifetime.page_seen(page_id, body.unsaved_edits, body.watching)
    return {
        "training": studio.has_active_run(),
        "closing_stops_training": studio.lifetime.closing_stops_training(),
        "others_have_edits": studio.lifetime.has_unsaved_edits(besides=page_id),
        "alerts": studio.settings.alerts,
    }


@router.post("/pages/{page_id}/closed")
async def page_closed(studio: StudioDep, page_id: str, body: PageClosedRequest):
    studio.lifetime.page_closed(page_id, body.warned)
    return {}


@router.post("/assistants/{assistant_id}")
async def assistant_seen(studio: StudioDep, assistant_id: str):
    """``gf-studio mcp`` sends this while its assistant is connected."""
    studio.lifetime.assistant_seen(assistant_id)
    return {}


@router.delete("/assistants/{assistant_id}")
async def assistant_left(studio: StudioDep, assistant_id: str):
    studio.lifetime.assistant_left(assistant_id)
    return {}
