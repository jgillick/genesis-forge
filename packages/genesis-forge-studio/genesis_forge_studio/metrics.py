"""What a run writes: the TensorBoard scalars and the training videos."""

from __future__ import annotations

import math
import threading
from pathlib import Path

# The two charts shown by default
TRAINING_TAGS = ("Train/mean_reward", "Train/mean_episode_length")

# The order metric groups are shown in; anything else comes after, alphabetically
GROUP_ORDER = ("Train", "Rewards", "Terminations", "Loss", "Policy", "Perf")


def tag_group(tag: str) -> str:
    """
    The group a tag is shown in: the part before its first ``/``.

    rsl_rl writes ``Train/mean_reward``, and the managers write ``Rewards / height_target``,
    so both separators are handled the same way.
    """
    return tag.split("/", 1)[0].strip() if "/" in tag else "Other"


def group_tags(tags: list[str]) -> list[dict]:
    """Tags grouped for display, in :data:`GROUP_ORDER` and then alphabetically."""
    groups: dict[str, list[str]] = {}
    for tag in sorted(tags):
        groups.setdefault(tag_group(tag), []).append(tag)
    order = {name: i for i, name in enumerate(GROUP_ORDER)}
    names = sorted(groups, key=lambda name: (order.get(name, len(order)), name.lower()))
    return [{"name": name, "tags": groups[name]} for name in names]


class ScalarReader:
    """
    Reads a run's TensorBoard scalars, picking up new events each time it's asked.

    The accumulator loads incrementally, so it's kept between requests; the lock covers
    requests for the same run arriving together.
    """

    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self._accumulator = None
        self._lock = threading.Lock()

    def _reload(self):
        if self._accumulator is None:
            if not any(self.log_dir.glob("events.out.tfevents.*")):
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
            return list(accumulator.Tags().get("scalars", [])) if accumulator else []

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
                    [event.step, event.value if math.isfinite(event.value) else None]
                    for event in accumulator.Scalars(tag)
                    if event.step > since_step
                ]
            return result


def list_videos(log_dir: Path) -> list[dict]:
    """
    A run's videos, newest first.

    VideoWrapper moves a video into ``videos/`` only once it's finished, so every file there
    can be played. They're ordered by time, since their names count episodes, steps or
    iterations depending on how the recording was triggered.
    """
    folder = log_dir / "videos"
    if not folder.is_dir():
        return []
    videos = []
    for path in folder.glob("*.mp4"):
        stat = path.stat()
        videos.append({"name": path.name, "mtime": stat.st_mtime, "size": stat.st_size})
    return sorted(videos, key=lambda v: v["mtime"], reverse=True)
