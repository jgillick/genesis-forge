import genesis as gs
from environment import Go2GaitTrainingEnv
from rsl_rl.runners import OnPolicyRunner

from genesis_forge.training import Experiment, train_parser
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

parser = train_parser(exp_name="go2-gait", max_iterations=2000)
args = parser.parse_args()


def training_cfg(num_envs: int):
    return {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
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
                "init_std": 1.0,
            },
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
        "seed": 1,
        "num_steps_per_env": round(
            98_304 / num_envs
        ),  # https://ar5iv.labs.arxiv.org/html/2109.11978
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy", "critic"]},
    }


def main():
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend, performance_mode=True)
    exp = Experiment.create(args.exp_name, training_cfg(args.num_envs))
    print(f"Logging to: {exp.log_dir}")

    # Create the environment
    env = Go2GaitTrainingEnv(
        num_envs=args.num_envs,
        headless=True,
        # Each training iteration steps the environment this many times
        steps_per_iteration=exp.cfg["num_steps_per_env"],
    )

    # Record videos at regular intervals
    env = VideoWrapper(
        env,
        video_length_sec=12,
        out_dir=exp.log_dir / "videos",
        iteration_trigger=lambda i: i > 0 and i % 2 == 0,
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
