"""VideoWrapper trigger scheduling, exercised without a Genesis scene or a real camera."""

import pytest
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.wrappers import VideoFilename, VideoWrapper
from genesis_forge.wrappers.wrapper import Wrapper


class FakeCamera:
    """Records the filenames it was asked to record to, and which env steps were rendered."""

    def __init__(self, env: "FakeEnv"):
        self.env = env
        self.recordings: list[str] = []
        self.frame_steps: list[int] = []

    @property
    def frames(self) -> int:
        return len(self.frame_steps)

    def start_recording(self, save_to_filename, fps):
        self.recordings.append(save_to_filename)

    def render(self):
        self.frame_steps.append(self.env.step_num)

    def stop_recording(self):
        pass


class FakeEnv(GenesisEnv):
    """Counts its own steps, and optionally terminates every ``episode_length`` steps."""

    def __init__(self, num_envs=2, dt=0.02, episode_length: int | None = None):
        super().__init__(num_envs=num_envs, dt=dt)
        self.camera = FakeCamera(self)
        self.step_num = 0
        self._episode_length = episode_length

    def build(self):
        pass

    def step(self, actions):
        self.step_num += 1
        self.step_count += 1
        zeros = torch.zeros(self.num_envs)
        done = torch.zeros(self.num_envs, dtype=torch.bool)
        if self._episode_length and self.step_num % self._episode_length == 0:
            done[:] = True
        return zeros, zeros, done, done, {}

    def close(self):
        pass


@pytest.fixture(autouse=True)
def no_exit_handlers(monkeypatch):
    """Keep recordings that a test leaves open from being saved when pytest exits."""
    monkeypatch.setattr("atexit.register", lambda fn: None)
    monkeypatch.setattr("atexit.unregister", lambda fn: None)


def run_steps(env, n):
    for _ in range(n):
        env.step(None)


def recording_names(env) -> list[str]:
    return [r.split("/")[-1] for r in env.unwrapped.camera.recordings]


def test_iteration_trigger_requires_steps_per_iteration(tmp_path):
    env = VideoWrapper(
        FakeEnv(), out_dir=str(tmp_path), iteration_trigger=lambda it: True
    )
    env.build()
    with pytest.raises(ValueError, match="steps_per_iteration"):
        env.step(None)


def test_only_one_trigger_allowed(tmp_path):
    with pytest.raises(AssertionError):
        VideoWrapper(
            FakeEnv(),
            out_dir=str(tmp_path),
            step_trigger=lambda s: True,
            iteration_trigger=lambda it: True,
        )


def test_step_count_starts_at_one(tmp_path):
    seen = []
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        step_trigger=lambda step: seen.append(step) or False,
    )
    env.build()
    run_steps(env, 3)
    assert seen == [1, 2, 3]


def test_episode_count_starts_at_one_and_is_checked_once_per_episode(tmp_path):
    seen = []
    env = VideoWrapper(
        FakeEnv(episode_length=4),
        out_dir=str(tmp_path),
        episode_trigger=lambda episode: seen.append(episode) or False,
    )
    env.build()
    run_steps(env, 12)
    assert seen == [1, 2, 3]


def test_episode_recording_starts_on_first_step_of_the_episode(tmp_path):
    # Episode 2 covers steps 5-8, so those are exactly the frames the video holds.
    env = VideoWrapper(
        FakeEnv(episode_length=4),
        out_dir=str(tmp_path),
        video_length_sec=0.08,  # four steps
        fps=50,  # one frame per step
        episode_trigger=lambda episode: episode == 2,
    )
    env.build()
    run_steps(env, 12)
    assert recording_names(env) == ["2.mp4"]
    assert env.unwrapped.camera.frame_steps == [5, 6, 7, 8]


def test_episode_recording_does_not_start_mid_episode(tmp_path):
    # A 6-step video started at the top of a 10-step episode finishes at step 7,
    # part way through that episode. The trigger fires for every episode, but the
    # next recording must wait for the start of episode 2 (step 11).
    env = VideoWrapper(
        FakeEnv(episode_length=10),
        out_dir=str(tmp_path),
        video_length_sec=0.12,  # six steps
        fps=50,  # one frame per step
        episode_trigger=lambda episode: True,
    )
    env.build()
    run_steps(env, 22)
    assert recording_names(env) == ["1.mp4", "2.mp4", "3.mp4"]
    assert env.unwrapped.camera.frame_steps == [
        *range(1, 7),
        *range(11, 17),
        *range(21, 23),
    ]


def test_episode_recording_ending_on_episode_boundary_restarts_immediately(tmp_path):
    # A video as long as the episode ends exactly where the next episode begins,
    # so back-to-back recordings cover every episode with no gaps.
    env = VideoWrapper(
        FakeEnv(episode_length=6),
        out_dir=str(tmp_path),
        video_length_sec=0.12,  # six steps
        fps=50,  # one frame per step
        episode_trigger=lambda episode: True,
    )
    env.build()
    run_steps(env, 12)
    assert recording_names(env) == ["1.mp4", "2.mp4"]
    assert env.unwrapped.camera.frame_steps == list(range(1, 13))


def test_iteration_trigger_called_once_per_iteration(tmp_path):
    seen = []
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: seen.append(it) or False,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 12)
    assert seen == [0, 1, 2]


def test_iteration_trigger_fires_on_the_first_step_of_the_iteration(tmp_path):
    # Iteration 1 covers steps 5-8, so those are exactly the frames the video holds.
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.08,  # four steps
        fps=50,  # one frame per step
        iteration_trigger=lambda it: it == 1,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 12)
    assert recording_names(env) == ["1.mp4"]
    assert env.unwrapped.camera.frame_steps == [5, 6, 7, 8]


def test_video_named_for_iteration_recording_started_on(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: it % 2 == 0,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 20)
    assert recording_names(env) == ["0.mp4", "2.mp4", "4.mp4"]


def test_iteration_offset_shifts_iteration_and_filename(tmp_path):
    seen = []
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: seen.append(it) or it % 2 == 0,
    )
    env.build()
    env.steps_per_iteration = 4
    env.iteration = 1000
    run_steps(env, 12)
    assert seen == [1000, 1001, 1002]
    assert recording_names(env) == ["1000.mp4", "1002.mp4"]


def test_resuming_continues_from_the_iteration_set_on_the_env(tmp_path):
    # The runner, and so the checkpoint's iteration, usually exists only after the env is built
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: True,
    )
    env.build()
    env.steps_per_iteration = 4
    env.iteration = 250
    run_steps(env, 8)
    assert recording_names(env) == ["250.mp4", "251.mp4"]


def test_iteration_is_the_one_on_the_unwrapped_env(tmp_path):
    # Set through an outer wrapper, the way a training script sets it
    video = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: True,
    )
    env = Wrapper(video)
    env.build()
    env.steps_per_iteration = 4
    env.iteration = 7
    run_steps(env, 4)
    assert video.unwrapped.steps_per_iteration == 4
    assert recording_names(video) == ["7.mp4"]


def test_deprecated_constructor_args_set_the_env_clock(tmp_path):
    seen = []
    with pytest.warns(DeprecationWarning) as warned:
        env = VideoWrapper(
            FakeEnv(),
            out_dir=str(tmp_path),
            video_length_sec=0.02,  # one step
            iteration_trigger=lambda it: seen.append(it) or False,
            steps_per_iteration=4,
            iteration_offset=1000,
        )
    messages = sorted(str(w.message) for w in warned)
    assert len(messages) == 2
    assert "Pass 'steps_per_iteration' to your environment" in messages[0]
    assert "Set 'env.iteration'" in messages[1]
    assert {w.filename for w in warned} == {__file__}  # Points at the caller
    assert env.unwrapped.steps_per_iteration == 4
    env.build()
    run_steps(env, 8)
    assert seen == [1000, 1001]


def test_no_deprecation_warning_without_the_deprecated_args(tmp_path, recwarn):
    VideoWrapper(FakeEnv(), out_dir=str(tmp_path))
    assert not [w for w in recwarn if w.category is DeprecationWarning]


def test_deprecated_iteration_offset_property_sets_the_env_iteration(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: True,
    )
    env.build()
    env.steps_per_iteration = 4
    with pytest.warns(DeprecationWarning):
        env.iteration_offset = 250
    with pytest.warns(DeprecationWarning):
        assert env.iteration_offset == 250
    run_steps(env, 4)
    assert recording_names(env) == ["250.mp4"]


def test_recording_spanning_iterations_does_not_restart_mid_iteration(tmp_path):
    # A 6-step video started at iteration 0 finishes at step 7, part way through
    # iteration 1. The trigger fires for every iteration but must wait for the
    # start of iteration 2 rather than restarting with a stale index.
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.12,  # six steps
        iteration_trigger=lambda it: True,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 9)
    assert recording_names(env) == ["0.mp4", "2.mp4"]


def test_recording_ending_on_iteration_boundary_restarts_on_that_boundary(tmp_path):
    # A 4-step video started at iteration 0 ends exactly where iteration 1 begins,
    # so back-to-back recordings cover every iteration with no gaps.
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.08,  # four steps
        iteration_trigger=lambda it: True,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 12)
    assert recording_names(env) == ["0.mp4", "1.mp4", "2.mp4"]


def test_video_records_exactly_video_length_steps_frames(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.1,  # five steps
        fps=50,  # one frame per step
        step_trigger=lambda step: step == 1,
    )
    env.build()
    run_steps(env, 20)
    assert env.video_length_steps == 5
    assert env.unwrapped.camera.frame_steps == [1, 2, 3, 4, 5]


def test_wait_for_episode_start_delays_recording_to_next_episode(tmp_path):
    # Iteration 1 triggers at step 5, part way through episode 1 (steps 1-6),
    # so the video waits for episode 2 to begin at step 7.
    env = VideoWrapper(
        FakeEnv(episode_length=6),
        out_dir=str(tmp_path),
        video_length_sec=0.08,  # four steps
        fps=50,  # one frame per step
        iteration_trigger=lambda it: it == 1,
        wait_for_episode_start=True,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 16)
    assert env.unwrapped.camera.frame_steps == [7, 8, 9, 10]


def test_wait_for_episode_start_names_video_for_iteration_it_started_on(tmp_path):
    # Iteration 11 triggers at step 5, but episode 2 begins at step 11, in iteration 12.
    env = VideoWrapper(
        FakeEnv(episode_length=10),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: it == 11,
        wait_for_episode_start=True,
    )
    env.build()
    env.steps_per_iteration = 4
    env.iteration = 10
    run_steps(env, 20)
    assert recording_names(env) == ["12.mp4"]


def test_wait_for_episode_start_starts_immediately_on_an_episode_boundary(tmp_path):
    # Iteration 0 starts on step 1, which is also the first step of episode 1.
    env = VideoWrapper(
        FakeEnv(episode_length=10),
        out_dir=str(tmp_path),
        video_length_sec=0.04,  # two steps
        fps=50,  # one frame per step
        iteration_trigger=lambda it: it == 0,
        wait_for_episode_start=True,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 10)
    assert recording_names(env) == ["0.mp4"]
    assert env.unwrapped.camera.frame_steps == [1, 2]


def test_wait_for_episode_start_ignores_triggers_while_waiting(tmp_path):
    # Every iteration triggers, but only one recording can be waiting at a time:
    # iterations 0-2 (steps 1-12) all fall in episode 1 and collapse into its video,
    # iterations 3-4 wait for episode 2 at step 13.
    env = VideoWrapper(
        FakeEnv(episode_length=12),
        out_dir=str(tmp_path),
        video_length_sec=0.04,  # two steps
        iteration_trigger=lambda it: True,
        wait_for_episode_start=True,
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 20)
    assert recording_names(env) == ["0.mp4", "3.mp4"]


def test_wait_for_episode_start_with_step_trigger(tmp_path):
    env = VideoWrapper(
        FakeEnv(episode_length=6),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        step_trigger=lambda step: step == 3,
        wait_for_episode_start=True,
    )
    env.build()
    run_steps(env, 12)
    assert recording_names(env) == ["7.mp4"]


def test_filename_string_names_every_video(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        step_trigger=lambda step: step in (1, 5),
        filename="latest.mp4",
    )
    env.build()
    run_steps(env, 8)
    assert recording_names(env) == ["latest.mp4", "latest.mp4"]


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        (VideoFilename.STEP, "7.mp4"),
        (VideoFilename.EPISODE, "3.mp4"),
        (VideoFilename.ITERATION, "101.mp4"),
    ],
)
def test_filename_enum_names_video_for_that_count(tmp_path, filename, expected):
    # Step 7 is the first step of episode 3, in iteration 1 (steps 5-8), offset by 100.
    env = VideoWrapper(
        FakeEnv(episode_length=3),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        step_trigger=lambda step: step == 7,
        filename=filename,
    )
    env.build()
    env.steps_per_iteration = 4
    env.iteration = 100
    run_steps(env, 8)
    assert recording_names(env) == [expected]


def test_filename_iteration_requires_steps_per_iteration(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        step_trigger=lambda step: True,
        filename=VideoFilename.ITERATION,
    )
    env.build()
    with pytest.raises(ValueError, match="steps_per_iteration"):
        env.step(None)


def test_filename_function_receives_step_episode_and_iteration(tmp_path):
    env = VideoWrapper(
        FakeEnv(episode_length=3),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: it == 1,
        filename=lambda step, episode, iteration: (
            f"s{step}_e{episode}_i{iteration}.mp4"
        ),
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 8)
    assert recording_names(env) == ["s5_e2_i1.mp4"]


def test_filename_function_iteration_is_none_without_steps_per_iteration(tmp_path):
    env = VideoWrapper(
        FakeEnv(),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        step_trigger=lambda step: step == 2,
        filename=lambda step, episode, iteration: f"{step}_{episode}_{iteration}.mp4",
    )
    env.build()
    run_steps(env, 4)
    assert recording_names(env) == ["2_1_None.mp4"]


def test_filename_function_called_when_waiting_recording_starts(tmp_path):
    # Iteration 1 triggers at step 5, but the recording waits for episode 2 at step 7.
    env = VideoWrapper(
        FakeEnv(episode_length=6),
        out_dir=str(tmp_path),
        video_length_sec=0.02,  # one step
        iteration_trigger=lambda it: it == 1,
        wait_for_episode_start=True,
        filename=lambda step, episode, iteration: (
            f"s{step}_e{episode}_i{iteration}.mp4"
        ),
    )
    env.build()
    env.steps_per_iteration = 4
    run_steps(env, 12)
    assert recording_names(env) == ["s7_e2_i1.mp4"]


def test_no_video_length_records_until_close(tmp_path):
    env = VideoWrapper(
        FakeEnv(episode_length=10),
        out_dir=str(tmp_path),
        video_length_sec=None,
        fps=50,  # one frame per step
        step_trigger=lambda step: step == 1,
        filename="play.mp4",
        logging=False,
    )
    env.build()
    camera = env.unwrapped.camera

    def write_video():
        tmp_video = tmp_path / ".tmp" / "play.mp4"
        tmp_video.parent.mkdir()
        tmp_video.touch()

    camera.stop_recording = write_video

    # Longer than the default length (400 steps), and across many episodes
    run_steps(env, 1000)
    assert env.video_length_steps is None
    assert recording_names(env) == ["play.mp4"]
    assert camera.frame_steps == list(range(1, 1001))
    assert not (tmp_path / "play.mp4").exists()

    env.close()
    assert (tmp_path / "play.mp4").exists()


def _recording_env(tmp_path, **kwargs):
    """A wrapper that records from step 1 until closed, with a camera that writes a video file on stop."""
    env = VideoWrapper(
        FakeEnv(**kwargs),
        out_dir=str(tmp_path),
        video_length_sec=None,
        step_trigger=lambda step: step == 1,
        filename="play.mp4",
        logging=False,
    )
    env.build()

    def write_video():
        tmp_video = tmp_path / ".tmp" / "play.mp4"
        tmp_video.parent.mkdir(exist_ok=True)
        tmp_video.touch()

    env.unwrapped.camera.stop_recording = write_video
    return env


def test_recording_is_saved_when_a_step_raises(tmp_path):
    # Genesis raises "Viewer closed." from the step after the viewer window is closed
    env = _recording_env(tmp_path)
    run_steps(env, 5)

    def viewer_closed(actions):
        raise RuntimeError("Viewer closed.")

    env.unwrapped.step = viewer_closed
    with pytest.raises(RuntimeError, match="Viewer closed."):
        env.step(None)
    assert (tmp_path / "play.mp4").exists()

    # Closing afterwards does not save it again
    (tmp_path / "play.mp4").unlink()
    env.close()
    assert not (tmp_path / "play.mp4").exists()


def test_recording_is_saved_at_exit_without_close(tmp_path, monkeypatch):
    registered = []
    monkeypatch.setattr("atexit.register", registered.append)
    monkeypatch.setattr("atexit.unregister", registered.remove)

    env = _recording_env(tmp_path)
    run_steps(env, 5)
    assert registered == [env.finish_recording]

    # Python exiting runs the registered handler
    registered[0]()
    assert (tmp_path / "play.mp4").exists()
    assert registered == []


def test_records_when_the_environment_was_built_before_wrapping(tmp_path):
    base = FakeEnv()
    base.build()
    env = VideoWrapper(
        base, out_dir=str(tmp_path), step_trigger=lambda step: step == 1, fps=50
    )
    run_steps(env, 3)
    assert recording_names(env) == ["1.mp4"]
    assert base.camera.frame_steps == [1, 2, 3]


def test_missing_camera_is_an_error_when_recording_starts(tmp_path):
    base = FakeEnv()
    del base.camera
    env = VideoWrapper(base, out_dir=str(tmp_path), step_trigger=lambda step: True)
    with pytest.raises(AssertionError, match="Camera not found"):
        env.step(None)
