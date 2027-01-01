"""Who's using the studio, and when it quits by itself."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass

# How long a window has to come back after it closes, since reloading the page closes it too
RELOAD_SEC = 10
# How long a page or an assistant can go without checking in before it counts as gone. Browsers
# slow a hidden page's timers down to once a minute.
GONE_SEC = 150
# How long the studio stays open with nothing using it. A browser can put a window to sleep, so
# this is long enough for someone to come back to one.
IDLE_QUIT_SEC = 30 * 60
WATCH_INTERVAL_SEC = 1
# A longer gap than this between two checks means the computer was asleep
ASLEEP_SEC = 30


@dataclass
class Page:
    """A window or tab that shows the studio."""

    #: When it last checked in, from time.monotonic
    seen_at: float
    unsaved_edits: bool
    #: The experiment whose runs the person is looking at, if they are
    watching: str | None = None


class Lifetime:
    """
    Keeps track of the pages and assistants that use the studio, and quits it when it should.

    It only quits by itself when :attr:`quits_by_itself` is set. That's for a studio in an app
    window, or one an assistant started, which could otherwise be left running out of sight.

    - It quits when its last window closes, which also stops a run that's training. The page warns
      about that first. If it couldn't, the run trains to its end.
    - It quits after :data:`IDLE_QUIT_SEC` with no pages, no assistants and no run.

    Args:
        has_active_run: Whether a run is training or waiting to.
    """

    def __init__(self, has_active_run: Callable[[], bool]):
        self.has_active_run = has_active_run
        self.quits_by_itself = False
        #: Stops the server. Set by the server when it starts.
        self.on_quit: Callable[[], None] | None = None
        self._pages: dict[str, Page] = {}
        #: When each assistant last checked in, by its id
        self._assistants: dict[str, float] = {}
        #: Pages that have closed. A check-in sent just before can arrive after.
        self._closed_pages: set[str] = set()
        #: When the last window closed, until another opens
        self._closed_at: float | None = None
        self._last_used_at = time.monotonic()
        self._checked_at = time.monotonic()

    def quit(self) -> None:
        if self.on_quit is not None:
            self.on_quit()

    """
    Checking in
    """

    def page_seen(
        self, page_id: str, unsaved_edits: bool, watching: str | None = None
    ) -> None:
        if page_id not in self._closed_pages:
            self._pages[page_id] = Page(time.monotonic(), unsaved_edits, watching)
            self._closed_at = None

    def page_closed(self, page_id: str, warned: bool) -> None:
        """
        Args:
            page_id: The page that closed.
            warned: Whether the person was told that closing it stops the run.
        """
        self._closed_pages.add(page_id)
        self._pages.pop(page_id, None)
        self._forget_gone()
        is_training = self.has_active_run()
        may_quit = warned or not is_training
        if may_quit and not self._pages:
            self._closed_at = time.monotonic()

    def page_opening(self, stays_open: bool) -> None:
        """
        Another ``gf-studio`` command is about to open a page, so don't quit before it loads.

        Args:
            stays_open: Whether the studio was asked to go on after the page closes.
        """
        self._closed_at = None
        self._last_used_at = time.monotonic()
        if stays_open:
            self.quits_by_itself = False

    def assistant_seen(self, assistant_id: str) -> None:
        self._assistants[assistant_id] = time.monotonic()

    def assistant_left(self, assistant_id: str) -> None:
        self._assistants.pop(assistant_id, None)

    """
    What the pages show
    """

    def has_unsaved_edits(self, besides: str | None = None) -> bool:
        """Whether any page has edits that aren't saved, not counting the page ``besides``."""
        self._forget_gone()
        return any(
            page.unsaved_edits
            for page_id, page in self._pages.items()
            if page_id != besides
        )

    def is_watching(self, experiment_id: str) -> bool:
        """Whether the person is looking at an experiment's runs."""
        self._forget_gone()
        return any(page.watching == experiment_id for page in self._pages.values())

    def closing_stops_training(self) -> bool:
        """Whether a run would stop if the page that's asking closed."""
        self._forget_gone()
        is_last_user = len(self._pages) <= 1 and not self._assistants
        return self.quits_by_itself and is_last_user and self.has_active_run()

    """
    Quitting
    """

    async def watch(self) -> None:
        """Quit when it's time to. Runs for as long as the studio does."""
        should_quit = False
        while not should_quit:
            await asyncio.sleep(WATCH_INTERVAL_SEC)
            self._skip_sleep()
            should_quit = self._should_quit()
        self.quit()

    def _skip_sleep(self) -> None:
        """
        Leave out the time the computer was asleep, so an open window has its usual time to check
        in. Windows counts that time in time.monotonic. Mac and Linux don't.
        """
        now = time.monotonic()
        gap = now - self._checked_at
        self._checked_at = now
        if gap < ASLEEP_SEC:
            return
        # Whatever was used since waking up can't end up in the future
        for page in self._pages.values():
            page.seen_at = min(now, page.seen_at + gap)
        self._assistants = {
            assistant_id: min(now, seen_at + gap)
            for assistant_id, seen_at in self._assistants.items()
        }
        self._last_used_at = min(now, self._last_used_at + gap)
        if self._closed_at is not None:
            self._closed_at = min(now, self._closed_at + gap)

    def _should_quit(self) -> bool:
        now = time.monotonic()
        self._forget_gone()
        if self._pages or self._assistants:
            # An assistant keeps the studio open after its window closes
            self._closed_at = None
            self._last_used_at = now
            return False
        if not self.quits_by_itself:
            return False
        if self._closed_at is not None:
            return now - self._closed_at >= RELOAD_SEC
        is_training = self.has_active_run()
        if is_training:
            self._last_used_at = now
            return False
        return now - self._last_used_at >= IDLE_QUIT_SEC

    def _forget_gone(self) -> None:
        """Forget the pages and assistants that ended without saying so, like in a crash."""
        oldest = time.monotonic() - GONE_SEC
        self._pages = {
            page_id: page
            for page_id, page in self._pages.items()
            if page.seen_at >= oldest
        }
        self._assistants = {
            assistant_id: seen_at
            for assistant_id, seen_at in self._assistants.items()
            if seen_at >= oldest
        }
