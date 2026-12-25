import genesis as gs
from environment import Go2StandUpEnv
from rsl_rl.runners import OnPolicyRunner

from genesis_forge.training import Experiment, train_parser
from genesis_forge.wrappers import RslRlWrapper, VideoFilename, VideoWrapper

parser = train_parser(exp_name="go2-stand-up", max_iterations=400)
args = parser.parse_args()


def training_cfg():
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.995,
            "lam": 0.95,
            "learning_rate": 5e-4,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.7,
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "seed": 1,
        "num_steps_per_env": 32,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    }


def main():
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend)
    exp = Experiment.create(args.exp_name, training_cfg())
    print(f"Logging to: {exp.log_dir}")

    # Create the environment
    env = Go2StandUpEnv(
        num_envs=args.num_envs,
        headless=True,
        # Each training iteration steps the environment this many times
        steps_per_iteration=exp.cfg["num_steps_per_env"],
    )

    # Record videos at regular intervals
    env = VideoWrapper(
        env,
        video_length_sec=9,
        out_dir=exp.log_dir / "videos",
        episode_trigger=lambda episode_id: episode_id % 2 == 0,
        filename=VideoFilename.ITERATION,
    )

    # Build the environment
    env = RslRlWrapper(env)
    env.build()
    env.reset()

    # Train
    print("💪 Training model...")
    runner = OnPolicyRunner(env, exp.cfg, str(exp.log_dir), device=gs.device)
    runner.add_git_repo_to_log(".")
    runner.learn(
        num_learning_iterations=args.max_iterations, init_at_random_ep_len=False
    )
    env.close()


if __name__ == "__main__":
    main()
