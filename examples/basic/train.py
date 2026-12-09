import genesis as gs
from environment import Go2BasicEnv
from rsl_rl.runners import OnPolicyRunner

from genesis_forge.training import Experiment, train_parser
from genesis_forge.wrappers import RslRlWrapper, VideoWrapper

parser = train_parser(exp_name="go2-basic", max_iterations=155)
args = parser.parse_args()


def training_cfg():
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
        "num_steps_per_env": 24,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
    }


def main():
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend)
    exp = Experiment.create(args.exp_name, training_cfg())
    print(f"Logging to: {exp.log_dir}")

    # The "--8<--" comments mark the part of this file shown in the Quick Start docs
    # --8<-- [start:train]
    # Create the environment
    env = Go2BasicEnv(num_envs=args.num_envs, headless=True)

    # Record videos at regular intervals
    env = VideoWrapper(
        env,
        video_length_sec=10,
        out_dir=exp.log_dir / "videos",
        episode_trigger=lambda e: True,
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
    # --8<-- [end:train]


if __name__ == "__main__":
    main()
