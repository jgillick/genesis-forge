"""
Drive the trained robot around the simulator with a gamepad.

Controls:
    Left stick up/down      drive forward/backward
    Left stick left/right   turn
    Right stick up/down     raise/lower the body (it returns to the middle height when released)
    Right stick left/right  pitch the body: right tips the nose down, left tips it up
"""

import sys
from pathlib import Path

import genesis as gs
from environment import PuckEnv

from genesis_forge.gamepads import Gamepad
from genesis_forge.training import (
    Experiment,
    load_rsl_rl_policy,
    play_parser,
    run_policy,
)
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

parser = play_parser(exp_name="puck")
parser.add_argument(
    "-r", "--record", action="store_true", help="Record the whole session to a video"
)
args = parser.parse_args()

THIS_DIR = Path(__file__).resolve().parent


def main():
    # Connect to gamepad
    print("🎮 Connecting to gamepad...")
    gamepad = Gamepad()
    if not gamepad.wait_for_connection(timeout=10):
        print("Error: No gamepad found. Connect one and try again.")
        sys.exit(1)

    backend = gs.cpu if args.device == "cpu" else gs.gpu

    gs.init(logging_level="warning", backend=backend)
    exp = Experiment.load(args.exp_name, args.checkpoint)

    # Set up the environment, without an episode time limit
    base_env = PuckEnv(
        num_envs=1, headless=False, max_episode_length_s=None, mode="play"
    )
    env = base_env
    if args.record:
        print(f"🎥 Recording video to {THIS_DIR}...")
        env = VideoWrapper(
            base_env,
            filename="play.mp4",
            out_dir=str(THIS_DIR),
            step_trigger=lambda _: True,
            video_length_sec=None,
        )
    env.build()

    # The left stick drives and turns.
    base_env.velocity_command.use_gamepad(
        gamepad,
        lin_vel_x_axis=1,
        ang_vel_z_axis=0,
        lin_vel_y_axis=None,
    )
    # The right stick up/down controls height
    base_env.height_command.use_gamepad(gamepad, range_axis=3, invert_axis=True)
    # The right stick left/right controls roll
    base_env.attitude_command.use_gamepad(gamepad, roll_axis=2)

    print(
        "\n"
        "  Left stick up/down      drive forward/backward\n"
        "  Left stick left/right   turn\n"
        "  Right stick up/down     raise/lower the body\n"
        "  Right stick left/right  roll the body\n"
    )

    # Load the trained policy and run it
    print(f"🎬 Loading {exp.checkpoint}...")
    env = RslRlWrapper(env)
    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)
    gamepad.stop()


if __name__ == "__main__":
    main()
