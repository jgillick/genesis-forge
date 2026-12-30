"""What a run writes: the TensorBoard scalars and the training videos."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
        ScalarEvent,
    )

# rsl_rl 6.1 renamed its "Train" group to "Training", and runs from either can be opened
TRAINING_GROUPS = ("Training", "Train")

# The two charts shown by default, without their group
TRAINING_METRICS = ("mean_reward", "mean_episode_length")

# The order metric groups are shown in; anything else comes after, alphabetically
GROUP_ORDER = (
    *TRAINING_GROUPS,
    "Rewards",
    "Terminations",
    "Loss",
    "Policy",
    "Model",
    "Optimizer",
    "Perf",
    "Performance",
)


def tag_group(tag: str) -> str:
    """
    The group a tag is shown in: the part before its first ``/``.

    rsl_rl writes ``Training/mean_reward``, and the managers write ``Rewards / height_target``,
    so both separators are handled the same way.
    """
    if "/" not in tag:
        return "Other"
    return tag.split("/", 1)[0].strip()


def training_tags(tags: list[str]) -> list[str]:
    """The tags of the charts shown by default, named the way the run that logged ``tags`` does."""
    logged = {tag_group(tag) for tag in tags}
    group = next(
        (name for name in TRAINING_GROUPS if name in logged), TRAINING_GROUPS[0]
    )
    return [f"{group}/{metric}" for metric in TRAINING_METRICS]


def group_tags(tags: list[str]) -> list[dict]:
    """Tags grouped for display, in :data:`GROUP_ORDER` and then alphabetically."""
    groups: dict[str, list[str]] = {}
    for tag in sorted(tags):
        groups.setdefault(tag_group(tag), []).append(tag)
    positions = {name: position for position, name in enumerate(GROUP_ORDER)}
    last = len(GROUP_ORDER)
    names = sorted(groups, key=lambda name: (positions.get(name, last), name.lower()))
    return [{"name": name, "tags": groups[name]} for name in names]


class ScalarReader:
    """
    Reads a run's TensorBoard scalars, picking up new events each time it's asked.

    TensorBoard's accumulator only reads what was added since the last time, so it's kept
    between requests. The lock keeps two requests for the same run from using it at once.

    Args:
        log_dir: The run's folder, which holds its event files.
    """

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self._accumulator: EventAccumulator | None = None
        self._lock = threading.Lock()

    def _reload(self) -> EventAccumulator | None:
        """The accumulator with the latest events, or None if the run hasn't logged any yet."""
        if self._accumulator is None:
            has_events = any(self.log_dir.glob("events.out.tfevents.*"))
            if not has_events:
                return None
            # Imported here, since TensorBoard is slow to import and the studio starts without it
            from tensorboard.backend.event_processing.event_accumulator import (
                EventAccumulator,
            )

            # 0 keeps every point, rather than a sample of them
            self._accumulator = EventAccumulator(
                str(self.log_dir), size_guidance={"scalars": 0}
            )
        self._accumulator.Reload()
        return self._accumulator

    def tags(self) -> list[str]:
        with self._lock:
            accumulator = self._reload()
            if accumulator is None:
                return []
            return list(accumulator.Tags().get("scalars", []))

    def scalars(
        self, tags: list[str] | None = None, since_step: int = -1
    ) -> dict[str, list[list[float | None]]]:
        """
        ``{tag: [[step, value], ...]}`` for the steps after ``since_step``. A value that isn't
        finite is None, since JSON has no NaN or infinity.
        """
        with self._lock:
            accumulator = self._reload()
            if accumulator is None:
                return {}
            available = set(accumulator.Tags().get("scalars", []))
            result = {}
            for tag in tags or sorted(available):
                if tag not in available:
                    result[tag] = []
                    continue
                result[tag] = [
                    [event.step, self._finite(event.value)]
                    for event in self._in_order(accumulator.Scalars(tag))
                    if event.step > since_step
                ]
            return result

    @staticmethod
    def _in_order(events: list[ScalarEvent]) -> list[ScalarEvent]:
        """
        The events without the ones that were logged over. rsl_rl logs some metrics by how many
        seconds it has trained, which starts from 0 again when a run is resumed.
        """
        kept: list[ScalarEvent] = []
        for event in events:
            is_out_of_order = bool(kept) and event.step < kept[-1].step
            if is_out_of_order:
                kept = [earlier for earlier in kept if earlier.step < event.step]
            kept.append(event)
        return kept

    @staticmethod
    def _finite(value: float) -> float | None:
        is_finite = math.isfinite(value)
        return value if is_finite else None


def list_videos(log_dir: Path) -> list[dict]:
    """
    A run's videos, newest first.

    VideoWrapper moves a video into ``videos/`` only once it's finished, so every file there
    can be played. They're ordered by time, since their names count episodes, steps or
    iterations, depending on what the recording was triggered by.
    """
    folder = log_dir / "videos"
    has_videos = folder.is_dir()
    if not has_videos:
        return []
    videos = []
    for path in folder.glob("*.mp4"):
        stat = path.stat()
        videos.append({"name": path.name, "mtime": stat.st_mtime, "size": stat.st_size})
    return sorted(videos, key=lambda video: video["mtime"], reverse=True)
