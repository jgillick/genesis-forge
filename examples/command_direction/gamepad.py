import genesis as gs
from environment import Go2CommandDirectionEnv

from genesis_forge.gamepads import Gamepad
from genesis_forge.training import (
    Experiment,
    load_rsl_rl_policy,
    play_parser,
    run_policy,
)
from genesis_forge.wrappers import RslRlWrapper

parser = play_parser(exp_name="go2-command")
args = parser.parse_args()


def main():
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend)
    exp = Experiment.load(args.exp_name, args.checkpoint)

    # Set up the environment, without an episode time limit
    env = Go2CommandDirectionEnv(num_envs=1, headless=False, max_episode_length_s=None)
    env.build()

    # Connect to gamepad
    print("🎮 Connecting to gamepad...")
    gamepad = Gamepad()
    env.velocity_command.use_gamepad(gamepad)

    # Load the trained policy and run it
    print(f"🎬 Loading {exp.checkpoint}...")
    env = RslRlWrapper(env)
    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)
    gamepad.stop()


if __name__ == "__main__":
    main()
