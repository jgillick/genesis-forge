from __future__ import annotations

import atexit
import math
import os
import warnings
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Any

import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.wrappers.wrapper import Wrapper

if TYPE_CHECKING:
    from genesis.vis.camera import Camera


class VideoFilename(Enum):
    """How the videos files are named"""

    STEP = "step"
    """Name the video for the step number."""
    EPISODE = "episode"
    """Name the video for the episode number of the watched environment."""
    ITERATION = "iteration"
    """Name the video for the training iteration. Requires ``env.steps_per_iteration``."""


def capped_cubic_episode_trigger(episode_id: int) -> bool:
    """The default episode trigger.

    This function will trigger recordings at the episode indices 0, 1, 8, 27, ..., :math:`k^3`, ..., 729, 1000, 2000, 3000, ...

    Args:
        episode_id: The episode number

    Returns:
        If to apply a video schedule number
    """
    if episode_id < 1000:
        return round(episode_id ** (1.0 / 3)) ** 3 == episode_id
    else:
        return episode_id % 1000 == 0


class VideoWrapper(Wrapper):
    """
    Automatically record videos during training at a regular step or episode intervals.

    Based on the RecordVideo wrapper from Gymnasium: https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/#gymnasium.wrappers.RecordVideo

    Recordings will be made from a dedicated camera, which you need to add to your environment (see the example below).
    Add ``debug=True`` to the camera if you want debug visuals in the videos.

    To control how frequently recordings are made specify **one** of ``episode_trigger``, ``step_trigger``, or
    ``iteration_trigger``. They should be functions returning a boolean that indicates whether a recording should
    be started at the current episode, step, or training iteration, respectively. Step and episode counts start at 1,
    so the first environment step is step 1 of episode 1. If no trigger is passed, a default ``episode_trigger``
    will be used, which records at the episode indices 1, 8, 27, ..., :math:`k^3`, ..., 729, 1000, 2000, 3000,.

    The training iteration comes from the environment, `GenesisEnv.iteration`, so the videos line up with anything
    else that uses it, like a curriculum. Pass ``steps_per_iteration`` when your training script creates the
    environment (``num_steps_per_env`` in RSL-RL), and ``iteration_trigger`` is called once at the start of every
    iteration. When you resume from a checkpoint, set ``env.iteration`` to the checkpoint's iteration, so the count
    and the video filenames line up with your training library's (see the example below).

    Set ``wait_for_episode_start`` to have every video begin at the start of an episode. A trigger then no longer
    starts the recording immediately; it waits for the next episode of the watched environment to begin. The video
    is named for the step or iteration it actually started on, which can be later than the one that triggered it.
    For example,if iteration 10 triggers a recording and the next episode begins in iteration 11, the video
    is named ``11.mp4``.

    Args:
        env: GenesisEnv
        camera_attr: The attribute of the base environment that contains the camera to use for recording.
        episode_trigger: Function that accepts an episode count integer (starting at 1) and returns ``True`` if a recording
                         should be started at this episode. Only called on the first step of an episode.
        step_trigger: Function that accepts a step count integer (starting at 1) and returns ``True`` if a recording should be started at this step
        iteration_trigger: Function that accepts a training iteration integer and returns ``True`` if a recording should be started at this iteration.
                           Requires ``env.steps_per_iteration`` to be set before the first step.
        steps_per_iteration: Deprecated: pass ``steps_per_iteration`` to your environment instead.
        iteration_offset: Deprecated: set ``env.iteration`` instead.
        wait_for_episode_start: Delay each triggered recording until the next episode of the watched environment begins.
                                Has no effect with ``episode_trigger``, which always starts on the first step of an episode.
        video_length_sec: Length of each video, in seconds. ``None`` records until the environment is closed, through
                          any episode resets.
        out_dir: Directory to save the videos to.
        fps: Frames per second for the video.
        env_idx: If triggering on episode, this is the index of the environment to be counting episodes for.
        filename: How to name each video, from the step, episode, and iteration the recording started on.
                  - A ``VideoFilename`` names the video for that count, e.g. ``VideoFilename.STEP`` gives ``1500.mp4``.
                  - A function is called as ``filename(step, episode, iteration)`` and returns the filename, including
                    its extension. ``iteration`` is ``None`` unless ``env.steps_per_iteration`` is set.
                  - A string is used as the filename for every video, so each one overwrites the last.
                  - ``None`` (the default) names the video for whichever count the trigger uses.

    Example::

        class MyEnv(GenesisEnv):
            __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)

                # Construct the scene
                self.scene = gs.Scene()

                # Assign a camera to the `camera` env attribute
                self.camera = scene.add_camera(pos=(-2.5, -1.5, 1.0))


        def train():
            env = MyEnv()
            env = VideoWrapper(
                env,
                camera_attr="camera",
                out_dir="./videos"
            )
            env.build()
            ...training code...

    Record every 1500 steps::

        env = MyEnv()
        env = VideoWrapper(
            env,
            camera_attr="camera",
            out_dir="./videos",
            step_trigger=lambda step: step % 1500 == 0
        )

    A recording in progress is saved when `close` is called, when a step raises (such as Genesis's
    "Viewer closed." error when the viewer window is closed), or when Python exits. Calling `close` is still
    the most reliable way to save it.

    Record a play session from start to end::

        env = VideoWrapper(
            env,
            camera_attr="camera",
            out_dir="./videos",
            step_trigger=lambda step: step == 1,
            video_length_sec=None,
            filename="play.mp4",
        )
        env.build()
        try:
            ...  # your play loop
        finally:
            env.close()

    Create a custom video filename::

        env = VideoWrapper(
            env,
            camera_attr="camera",
            out_dir="./videos",
            iteration_trigger=lambda it: it % 50 == 0,
            filename=lambda step, episode, iteration: f"ep{episode}_step{step}.mp4",
        )

    Record every 50 RSL-RL training iterations::

        train_cfg = {"num_steps_per_env": 24, ...}
        env = MyEnv(steps_per_iteration=train_cfg["num_steps_per_env"])
        env = VideoWrapper(
            env,
            camera_attr="camera",
            out_dir="./videos",
            iteration_trigger=lambda it: it % 50 == 0,
        )
        env = RslRlWrapper(env)
        env.build()

    Resuming from a checkpoint with RSL-RL::

        env = MyEnv(steps_per_iteration=train_cfg["num_steps_per_env"])
        env = VideoWrapper(
            env,
            camera_attr="camera",
            out_dir="./videos",
            iteration_trigger=lambda it: it % 50 == 0,
        )
        env = RslRlWrapper(env)
        env.build()

        runner = OnPolicyRunner(env, train_cfg, log_dir)
        runner.load("./logs/model_1000.pt")
        env.iteration = runner.current_learning_iteration
        runner.learn(num_learning_iterations=500)
    """

    def __init__(
        self,
        env: GenesisEnv | Wrapper,
        camera_attr: str = "camera",
        video_length_sec: float | None = 8,
        episode_trigger: Callable[[int], bool] | None = None,
        step_trigger: Callable[[int], bool] | None = None,
        iteration_trigger: Callable[[int], bool] | None = None,
        steps_per_iteration: int | None = None,
        iteration_offset: int | None = None,
        wait_for_episode_start: bool = False,
        out_dir: str = "./videos",
        fps: int = 60,
        env_idx: int = 0,
        filename: (
            str | VideoFilename | Callable[[int, int, int | None], str] | None
        ) = None,
        logging: bool = True,
    ):
        super().__init__(env)
        self._is_recording: bool = False
        self._logging: bool = logging
        self._current_step: int = 1
        self._current_episode: int = 1
        self._episode_step: int = 1
        self._recording_start_step: int = 0
        self._recording_stop_step: int | None = None
        self._recording_name: str = "recording"
        self._wait_for_episode_start = wait_for_episode_start
        self._recording_pending: bool = False

        self._cam: Camera | None = None
        self._camera_attr = camera_attr
        self._out_dir = out_dir
        self._video_length_steps: int | None = (
            None if video_length_sec is None else math.ceil(video_length_sec / self.dt)
        )
        self._steps_per_frame = max(
            1, round(1.0 / fps / self.dt)
        )  # max prevents division by zero
        self._actual_fps = round(1.0 / self.dt / self._steps_per_frame)
        self._env_idx = env_idx

        if (
            episode_trigger is None
            and step_trigger is None
            and iteration_trigger is None
        ):
            episode_trigger = capped_cubic_episode_trigger

        trigger_count = sum(
            x is not None for x in [episode_trigger, step_trigger, iteration_trigger]
        )
        assert trigger_count == 1, "Must specify only one trigger"

        # Determine how to name the file
        if filename is None:
            if iteration_trigger is not None:
                filename = VideoFilename.ITERATION
            elif step_trigger is not None:
                filename = VideoFilename.STEP
            else:
                filename = VideoFilename.EPISODE
        self._filename = filename

        self.episode_trigger = episode_trigger
        self.step_trigger = step_trigger
        self.iteration_trigger = iteration_trigger

        # Whether the most recent step was the first of its iteration
        self._last_iteration: int | None = None
        self._iteration_started: bool = False

        if steps_per_iteration is not None:
            warnings.warn(
                "VideoWrapper's steps_per_iteration is deprecated. Pass "
                "steps_per_iteration to your environment when you create it instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.steps_per_iteration = steps_per_iteration
        if iteration_offset is not None:
            warnings.warn(
                "VideoWrapper's iteration_offset is deprecated. Set env.iteration in "
                "your training script instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.iteration = iteration_offset

        # Videos are encoded into a scratch directory and moved into place once complete.
        self._tmp_dir = os.path.join(self._out_dir, ".tmp")

        os.makedirs(self._out_dir, exist_ok=True)

    @property
    def video_length_steps(self) -> int | None:
        """
        The number of steps that will be recorded for each video, or ``None`` if it records until closed.
        """
        return self._video_length_steps

    @property
    def iteration_offset(self) -> int:
        """Deprecated: use `iteration`, which is the environment's own training iteration."""
        warnings.warn(
            "VideoWrapper.iteration_offset is deprecated. Use env.iteration instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.iteration

    @iteration_offset.setter
    def iteration_offset(self, value: int) -> None:
        warnings.warn(
            "VideoWrapper.iteration_offset is deprecated. Set env.iteration instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.iteration = value

    def build(self) -> None:
        """Load the camera from the environment."""
        super().build()
        self._load_camera()

    def _load_camera(self) -> None:
        """Find the recording camera on the base environment."""
        self._cam = getattr(self.unwrapped, self._camera_attr, None)
        assert self._cam is not None, (
            f"Camera not found at attribute: {self.unwrapped.__class__.__name__}.{self._camera_attr}"
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Record a video image at each step."""
        try:
            (
                observations,
                rewards,
                terminateds,
                truncateds,
                extras,
            ) = super().step(actions)
        except BaseException:
            # The session is ending (e.g. the viewer was closed), so save what was recorded
            self.finish_recording()
            raise

        self._update_iteration()

        # Stop recording if the recording stop step is reached
        if (
            self._is_recording
            and self._recording_stop_step is not None
            and self._recording_stop_step <= self._current_step
        ):
            self.finish_recording()

        self._check_recording_trigger()
        if self._is_recording:
            if self._current_step % self._steps_per_frame == 0 and self._cam:
                self._cam.render()

        # Increment episode count if the watched environment has terminated or truncated
        if self._is_done(terminateds) or self._is_done(truncateds):
            self._current_episode += 1
            self._episode_step = 1
        else:
            self._episode_step += 1
        self._current_step += 1

        return (
            observations,
            rewards,
            terminateds,
            truncateds,
            extras,
        )

    def close(self):
        """Finish recording on close"""
        if self._is_recording:
            self.finish_recording()
        super().close()

    def start_recording(self):
        """Start recording a video."""
        # The camera is normally found in build(), but the environment may have been built before it was wrapped
        if self._cam is None:
            self._load_camera()

        self._is_recording = True
        self._recording_start_step = self._current_step
        self._recording_name = self._video_filename()
        self._recording_stop_step = (
            None
            if self._video_length_steps is None
            else self._current_step + self._video_length_steps
        )

        # Save the recording even if the script exits without closing the environment
        atexit.register(self.finish_recording)

        filepath = os.path.join(self._tmp_dir, self._recording_name)
        self._cam.start_recording(
            save_to_filename=filepath,
            fps=self._actual_fps,  # pyright: ignore[reportCallIssue]
        )

    def finish_recording(self):
        """
        Stop recording and save the video.
        """
        if not self._is_recording or self._cam is None:
            return
        atexit.unregister(self.finish_recording)

        # Save recording
        filepath = os.path.join(self._out_dir, self._recording_name)
        tmp_filepath = os.path.join(self._tmp_dir, self._recording_name)
        if self._logging:
            print(f"Saving recording to {filepath}")
        self._cam.stop_recording()
        if os.path.exists(tmp_filepath):
            os.replace(tmp_filepath, filepath)

        # Reset recording state
        self._is_recording = False
        self._recording_stop_step = None

    def _check_recording_trigger(self) -> bool:
        """Check if a recording should be started"""
        if self._is_recording:
            return False

        # Check the recording triggers
        if not self._recording_pending:
            self._recording_pending = self._is_triggered()
        if not self._recording_pending:
            return False

        # Hold a triggered recording until the watched env starts a new episode
        if self._wait_for_episode_start and self._episode_step > 1:
            return False

        self._recording_pending = False
        self.start_recording()
        return True

    def _is_triggered(self) -> bool:
        """Check if the active trigger fires on the current step"""
        if self.episode_trigger is not None:
            # Only start on the first step of an episode, never part way through one
            if self._episode_step > 1:
                return False
            return self.episode_trigger(self._current_episode)
        if self.step_trigger is not None:
            return self.step_trigger(self._current_step)
        if self.iteration_trigger is not None:
            # Only trigger on the first step of each iteration
            if not self._iteration_started:
                return False
            return self.iteration_trigger(self._current_iteration())
        return False

    def _update_iteration(self) -> None:
        """
        Note whether the step just taken was the first of its training iteration, and
        check the clock is set if a trigger or filename needs it.
        """
        if self.steps_per_iteration is None:
            if (
                self.iteration_trigger is not None
                or self._filename == VideoFilename.ITERATION
            ):
                raise ValueError(
                    "VideoWrapper needs the training iteration for iteration_trigger or "
                    "VideoFilename.ITERATION, so pass steps_per_iteration when you create "
                    'the environment, for example MyEnv(steps_per_iteration=cfg["num_steps_per_env"]) '
                    "for RSL-RL."
                )
            return
        iteration = self.iteration
        self._iteration_started = iteration != self._last_iteration
        self._last_iteration = iteration

    def _current_iteration(self) -> int | None:
        """The training iteration the current step belongs to, or None without ``env.steps_per_iteration``"""
        if self.steps_per_iteration is None:
            return None
        return self.iteration

    def _video_filename(self) -> str:
        """The filename for a video starting on the current step"""
        filename = self._filename
        if isinstance(filename, str):
            return filename
        if isinstance(filename, VideoFilename):
            index = {
                VideoFilename.STEP: self._current_step,
                VideoFilename.EPISODE: self._current_episode,
                VideoFilename.ITERATION: self._current_iteration(),
            }[filename]
            return f"{index}.mp4"
        return filename(
            self._current_step, self._current_episode, self._current_iteration()
        )

    def _is_done(self, term_buffer: torch.Tensor | None) -> bool:
        """
        Check if the watched environment has terminated or truncated.

        Args:
            term_buffer: The termination buffer to check.

        Returns:
            True if the watched environment has terminated or truncated, False otherwise.
        """
        if term_buffer is None:
            return False
        value = term_buffer[self._env_idx]
        return bool(value.item()) if isinstance(value, torch.Tensor) else bool(value)
