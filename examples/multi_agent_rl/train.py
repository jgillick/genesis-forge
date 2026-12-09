"""Train Go2 velocity tracking with SKRL MAPPO (MASQ-style per-leg agents)."""

from __future__ import annotations

import argparse

import genesis as gs
from env_wrapper import SkrlMasqWrapper
from environment import Go2MasqLocomotionEnv
from models import MasqGaussianPolicy, MasqValue, MpsCompatRunningStandardScaler
from skrl.memories.torch import RandomMemory
from skrl.multi_agents.torch import ExperimentCfg
from skrl.multi_agents.torch.mappo import MAPPO
from skrl.multi_agents.torch.mappo.mappo_cfg import MAPPO_CFG
from skrl.trainers.torch import SequentialTrainer

from genesis_forge.training import Experiment
from genesis_forge.wrappers import VideoWrapper

EXPERIMENT_NAME = "go2-multi-agent"

# Transitions per agent before each MAPPO update (buffer ≈ rollouts x num_envs)
ROLLOUTS = 16

parser = argparse.ArgumentParser()
parser.add_argument("-n", "--num_envs", type=int, default=4096)
parser.add_argument(
    "-t",
    "--timesteps",
    type=int,
    default=15_000,
    help="Trainer timesteps",
)
parser.add_argument("-d", "--device", type=str, default="gpu", choices=("gpu", "cpu"))
parser.add_argument("-e", "--exp_name", type=str, default=EXPERIMENT_NAME)
args = parser.parse_args()


def main() -> None:
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend, performance_mode=True)

    # The MAPPO configuration needs the environment's agents, so it's saved below
    exp = Experiment.create(args.exp_name)
    print(f"Logging to: {exp.log_dir}")

    # Create environment
    env = Go2MasqLocomotionEnv(num_envs=args.num_envs, headless=True)
    env = VideoWrapper(
        env,
        camera_attr="camera",
        video_length_sec=12,
        out_dir=exp.log_dir / "videos",
        episode_trigger=lambda episode_id: episode_id % 2 == 0,
        logging=False,
    )
    env.build()
    env.reset()

    # Add SKRL wrapper
    wrapped = SkrlMasqWrapper(env)
    agents = list(wrapped.possible_agents)

    # All agents share the same observation/action/state structure (per-leg MASQ agents)
    obs_space = wrapped.observation_spaces[agents[0]]
    action_space = wrapped.action_spaces[agents[0]]
    state_space = wrapped.state_spaces[agents[0]]

    # MAPPO learning configuration
    def for_each_agent(v):
        return {uid: v for uid in agents}

    cfg = MAPPO_CFG(
        rollouts=ROLLOUTS,
        learning_epochs=5,
        mini_batches=4,
        entropy_loss_scale=0.01,
        discount_factor=0.99,
        gae_lambda=0.95,
        learning_rate=3e-4,
        random_timesteps=0,
        learning_starts=0,
        value_loss_scale=1.0,
        grad_norm_clip=0.5,
        learning_rate_scheduler_kwargs=for_each_agent({}),
        # Running mean/std normalization -- keeps the policy/critic robust to the
        # reset-boundary observation jumps in this environment's velocity/gravity
        # channels, and to the value function's own return scale.
        observation_preprocessor=for_each_agent(MpsCompatRunningStandardScaler),
        observation_preprocessor_kwargs=for_each_agent(
            {"size": obs_space, "device": gs.device}
        ),
        state_preprocessor=for_each_agent(MpsCompatRunningStandardScaler),
        state_preprocessor_kwargs=for_each_agent(
            {"size": state_space, "device": gs.device}
        ),
        value_preprocessor=for_each_agent(MpsCompatRunningStandardScaler),
        value_preprocessor_kwargs=for_each_agent({"size": 1, "device": gs.device}),
        experiment=ExperimentCfg(
            directory=str(exp.log_dir.parent),
            experiment_name=exp.log_dir.name,
            write_interval=max(1, args.timesteps // 100),
            checkpoint_interval=max(1000, args.timesteps // 10),
        ),
    )
    exp.save_cfg(cfg)

    # SKRL memory is (rollout_steps, num_envs, …); use rollouts as the time axis (see skrl Runner).
    memories = {
        uid: RandomMemory(
            memory_size=ROLLOUTS,
            num_envs=args.num_envs,
            device=gs.device,
        )
        for uid in agents
    }

    # Create agent models
    models: dict[str, dict] = {}
    for uid in agents:
        models[uid] = {
            "policy": MasqGaussianPolicy(
                obs_space, action_space, clip_actions=False, device=gs.device
            ),
            "value": MasqValue(state_space, device=gs.device),
        }
    agent = MAPPO(
        possible_agents=agents,
        models=models,
        memories=memories,
        observation_spaces=wrapped.observation_spaces,
        state_spaces=wrapped.state_spaces,
        action_spaces=wrapped.action_spaces,
        device=gs.device,
        cfg=cfg,
    )
    print(agent)

    # Train
    trainer_cfg = {
        "timesteps": args.timesteps,
        "headless": True,
        "close_environment_at_exit": True,
        "environment_info": "episode",
    }
    SequentialTrainer(env=wrapped, agents=agent, cfg=trainer_cfg).train()
    wrapped.close()


if __name__ == "__main__":
    main()
