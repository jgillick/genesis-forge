"""Evaluate a trained SKRL MAPPO policy (MASQ-style per-leg agents)."""

from __future__ import annotations

import genesis as gs
import torch
from env_wrapper import SkrlMasqWrapper
from environment import Go2MasqLocomotionEnv
from models import MasqGaussianPolicy, MasqValue
from skrl.multi_agents.torch.mappo import MAPPO

from genesis_forge.training import Experiment, play_parser

parser = play_parser(exp_name="go2-multi-agent")
args = parser.parse_args()


def main() -> None:
    backend = gs.cpu if args.device == "cpu" else gs.gpu
    gs.init(logging_level="warning", backend=backend)

    # skrl saves its checkpoints, and its best policy, to checkpoints/ in the log folder
    exp = Experiment.load(
        args.exp_name, args.checkpoint, checkpoint_pattern="checkpoints/agent_*.pt"
    )

    # Without -c, run the best policy, or the latest one if there's no best yet
    best = exp.log_dir / "checkpoints" / "best_agent.pt"
    if args.checkpoint is None and best.is_file():
        exp.checkpoint = best
    print(f"🎬 Loading {exp.checkpoint}...")

    # Setup environment
    core_env = Go2MasqLocomotionEnv(num_envs=1, headless=False)
    env = core_env
    env.build()
    env.reset()

    # Setup SKRL
    wrapped = SkrlMasqWrapper(env)
    agents = list(wrapped.possible_agents)

    obs_space = wrapped.observation_spaces[agents[0]]
    action_space = wrapped.action_spaces[agents[0]]
    state_space = wrapped.state_spaces[agents[0]]

    models: dict[str, dict] = {}
    for uid in agents:
        models[uid] = {
            "policy": MasqGaussianPolicy(
                obs_space, action_space, clip_actions=False, device=gs.device
            ),
            "value": MasqValue(state_space, device=gs.device),
        }

    # cfg here only needs to be compatible with the checkpoint modules; learning params won't be used.
    # def for_each_agent(v):
    #     return {uid: v for uid in agents}

    # cfg = MAPPO_CFG(
    #     rollouts=1,
    #     learning_epochs=1,
    #     mini_batches=1,
    #     random_timesteps=0,
    #     learning_starts=0,
    #     learning_rate_scheduler_kwargs=for_each_agent({}),
    #     observation_preprocessor_kwargs=for_each_agent({}),
    #     state_preprocessor_kwargs=for_each_agent({}),
    #     value_preprocessor_kwargs=for_each_agent({}),
    #     experiment=ExperimentCfg(
    #         directory="./logs",
    #         experiment_name=EXPERIMENT_NAME,
    #         write_interval=-1,
    #         checkpoint_interval=-1,
    #     ),
    # )

    agent = MAPPO(
        possible_agents=agents,
        models=models,
        memories=None,
        observation_spaces=wrapped.observation_spaces,
        state_spaces=wrapped.state_spaces,
        action_spaces=wrapped.action_spaces,
        device=gs.device,
        cfg=exp.cfg,
    )
    agent.load(str(exp.checkpoint))
    agent.enable_training_mode(False, apply_to_models=True)

    obs, _info = wrapped.reset()
    cumulative = torch.zeros((1,), dtype=torch.float32, device=gs.device)

    try:
        steps = 1000
        for t in range(steps):
            states = wrapped.state()
            actions, _ = agent.act(obs, states, timestep=t, timesteps=steps)
            obs, rewards, _terminated, _truncated, _info = wrapped.step(actions)
            # team reward is duplicated per agent; take first agent's reward
            r0 = rewards[agents[0]].view(-1)
            cumulative += r0
    except KeyboardInterrupt:
        pass
    except gs.GenesisException as e:
        if str(e) != "Viewer closed.":
            raise
    except Exception:
        raise
    wrapped.close()


if __name__ == "__main__":
    main()
