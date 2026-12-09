import genesis as gs
from environment import WheeledRobotCommandDirectionEnv

from genesis_forge.training import (
    Experiment,
    load_rsl_rl_policy,
    play_parser,
    run_policy,
)
from genesis_forge.wrappers import RslRlWrapper

parser = play_parser(exp_name="wheeled-robot-command")
args = parser.parse_args()


def main():
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend)
    exp = Experiment.load(args.exp_name, args.checkpoint)

    # Set up the environment, with one robot and the viewer
    env = WheeledRobotCommandDirectionEnv(num_envs=1, headless=False)
    env = RslRlWrapper(env)
    env.build()

    # Load the trained policy and run it
    print(f"🎬 Loading {exp.checkpoint}...")
    policy = load_rsl_rl_policy(env, exp)
    run_policy(env, policy)


if __name__ == "__main__":
    main()
