// Starting points for writing your own MDP functions, one per kind the builder can pick
import { uniqueName } from "../shared/names";

export interface FunctionKind {
  /** What the builder calls this kind, like "reward" */
  noun: string;
  /** The module next to the spec that new functions of this kind go in */
  module: string;
  /** The class it extends */
  base: "MdpFn" | "EventMdpFn" | "CurriculumMdpFn";
  /** The class name a new function gets, before you rename it */
  name: string;
  /** What it returns, for the editor's help */
  returns: string;
  /** The Python code under the class line */
  body: string;
}

/** What to open the code editor with, from a field that picks a function. */
export interface CodeRequest {
  module: string;
  /** The kind of function the field takes, a key of FUNCTION_KINDS */
  category: string;
  /** Add a new function from the kind's template */
  create?: boolean;
  /** The full name of the function the field has now, which the editor picks to try */
  fn?: string;
  /** The arguments the field has for that function, to try it with */
  args?: Record<string, unknown>;
  /** Puts a function in the field, by its full name */
  onUse?: (fn: string) => void;
}

/** The kinds of function you can write, by the category a field picks from. */
export const FUNCTION_KINDS: Record<string, FunctionKind> = {
  reward: {
    noun: "reward",
    module: "my_rewards",
    base: "MdpFn",
    name: "new_reward",
    returns:
      "One number per environment, shape (num_envs,). Higher is better; the manager multiplies it by the weight.",
    body: `    """
    Reward for keeping the robot's base near a height. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: posture
    """

    # Each field is a setting you can change in the studio
    target_height: float = 0.3

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        height = env.robot.get_pos()[:, 2]
        # Zero at the target, more negative the further away it is
        return -torch.square(height - self.target_height)
`,
  },
  observation: {
    noun: "observation",
    module: "my_observations",
    base: "MdpFn",
    name: "new_observation",
    returns: "One row of numbers per environment, shape (num_envs, N). This is what the policy sees.",
    body: `    """
    The height of the robot's base. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: posture
    """

    scale: float = 1.0

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        # [:, 2:3] keeps a column, so the shape is (num_envs, 1) rather than (num_envs,)
        return env.robot.get_pos()[:, 2:3] * self.scale
`,
  },
  termination: {
    noun: "termination",
    module: "my_terminations",
    base: "MdpFn",
    name: "new_termination",
    returns: "True or False per environment, shape (num_envs,). True ends that environment's episode.",
    body: `    """
    Ends the episode when the robot's base drops too low. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: survival, posture
    """

    min_height: float = 0.15

    def __call__(self, env: GenesisEnv) -> torch.Tensor:
        return env.robot.get_pos()[:, 2] < self.min_height
`,
  },
  startup: {
    noun: "startup event",
    module: "my_events",
    base: "EventMdpFn",
    name: "new_startup_event",
    returns:
      "Nothing: it changes the environments in envs_idx, once, when they're built. Every environment is built at once.",
    body: `    """
    Gives each environment's robot its own amount of grip, for the whole run. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: randomization, contact
    """

    ratio_range: tuple[float, float] = (0.7, 1.3)

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        # One ratio per environment, for every link of the robot
        links = list(range(env.robot.n_links))
        ratio = torch.empty(len(envs_idx), len(links), device=gs.device).uniform_(*self.ratio_range)
        env.robot.set_friction_ratio(ratio, links_idx_local=links, envs_idx=envs_idx)
`,
  },
  reset: {
    noun: "reset",
    module: "my_resets",
    base: "EventMdpFn",
    name: "new_reset",
    returns: "Nothing: it changes the environments that are resetting, envs_idx, before their next episode starts.",
    body: `    """
    Puts the robot's base at a height when its environment resets. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: posture
    """

    height: float = 0.4

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        pos = env.robot.get_pos(envs_idx=envs_idx)
        pos[:, 2] = self.height
        env.robot.set_pos(pos, envs_idx=envs_idx)
`,
  },
  event: {
    noun: "event",
    module: "my_events",
    base: "EventMdpFn",
    name: "new_event",
    returns: "Nothing: it changes the environments in envs_idx, partway through their episodes.",
    body: `    """
    Stops the robot's joints moving, all at once. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: joints
    """

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor):
        env.robot.zero_all_dofs_velocity(envs_idx)
`,
  },
  curriculum: {
    noun: "curriculum step",
    module: "my_curriculum",
    base: "CurriculumMdpFn",
    name: "new_curriculum_step",
    returns:
      "Nothing: it changes the environment as training goes on. It runs once per training iteration. Give __call__ an envs_idx argument too, and it runs for the environments whose episodes just ended.",
    body: `    """
    Makes the episodes a little longer each time it runs. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: schedule
    """

    seconds: float = 0.1
    longest: float = 30.0

    def __call__(self, env: GenesisEnv):
        length = env.max_episode_length_sec + self.seconds
        env.set_max_episode_length(min(length, self.longest))
`,
  },
  condition: {
    noun: "condition",
    module: "my_curriculum",
    base: "MdpFn",
    name: "new_condition",
    returns:
      "For a curriculum's When: one True or False. For terrain_level's Promote and Demote, which pass envs_idx: a True or False for each of those environments, shape (len(envs_idx),).",
    body: `    """
    True once training has reached an iteration. This line is the help in the studio.

    The last line tags it, to find it by in the studio.

    Tags: schedule
    """

    iteration: int = 100

    def __call__(self, env: GenesisEnv, envs_idx: torch.Tensor | None = None) -> bool | torch.Tensor:
        reached = env.iteration >= self.iteration
        if envs_idx is None:
            return reached
        return torch.full((len(envs_idx),), reached, device=gs.device)
`,
  },
};

/** The kind of function a field picks. A category without a kind of its own gets the reward's. */
export const functionKindOf = (category: string): FunctionKind => FUNCTION_KINDS[category] ?? FUNCTION_KINDS.reward;

/** What a new module starts with. */
const MODULE_HEADER = `"""
Your own MDP functions for this experiment. Every class here can be picked in the studio, and its
fields are the settings shown there.
"""

from dataclasses import dataclass

import genesis as gs
import torch

from genesis_forge.genesis_env import GenesisEnv
from genesis_forge.managers.config import CurriculumMdpFn, EventMdpFn, MdpFn
`;

/** The names of the classes a module defines, in the order they're written. */
export function classNames(source: string): string[] {
  return [...source.matchAll(/^class\s+([A-Za-z_]\w*)\s*\(/gm)].map(([, name]) => name);
}

/**
 * The two optional methods every kind of function can have, added before its __call__. They do
 * nothing yet. They show you where to keep something between steps.
 */
const LIFECYCLE = `    def build(self):
        # Runs once before training starts, and again whenever a setting above changes.
        # Make what this function keeps between steps here, one row per environment:
        #     self.previous = torch.zeros(self.env.num_envs, device=gs.device)
        pass

    def reset(self, envs_idx: torch.Tensor):
        # Runs when some environments start a new episode; envs_idx says which.
        # Clear what you keep for those environments:
        #     self.previous[envs_idx] = 0.0
        pass

`;

/** Adds a new function of ``kind`` to the end of ``source``, or to a new module if it's null. */
export function withNewFunction(source: string | null, kind: FunctionKind): { source: string; name: string } {
  const module = source ?? MODULE_HEADER;
  const name = uniqueName(kind.name, classNames(module));
  const body = kind.body.replace("    def __call__", `${LIFECYCLE}    def __call__`);
  const code = `@dataclass(kw_only=True, eq=False)\nclass ${name}(${kind.base}):\n${body}`;
  return { source: `${module.trimEnd()}\n\n\n${code}`, name };
}

/** Common code for these functions. The editor lists it, and suggests it as you type. */
export const HINTS: { label: string; detail: string }[] = [
  { label: "env.robot.get_pos()", detail: "base position, (num_envs, 3)" },
  { label: "env.robot.get_quat()", detail: "base orientation w, x, y, z, (num_envs, 4)" },
  { label: "env.robot.get_vel()", detail: "base velocity, (num_envs, 3)" },
  { label: "env.robot.get_ang()", detail: "base angular velocity, (num_envs, 3)" },
  { label: "env.robot.get_dofs_position()", detail: "joint positions, (num_envs, n_dofs)" },
  { label: "env.robot.get_dofs_velocity()", detail: "joint velocities, (num_envs, n_dofs)" },
  { label: "env.num_envs", detail: "how many environments run at once" },
  { label: "env.dt", detail: "seconds per step" },
  { label: "torch.square(x)", detail: "x², element by element" },
  { label: "torch.norm(x, dim=-1)", detail: "length of each row" },
  { label: "torch.exp(-x)", detail: "1 at zero, falling towards 0" },
  { label: "torch.clamp(x, min, max)", detail: "keep x in a range" },
  { label: "torch.zeros(env.num_envs, device=gs.device)", detail: "a buffer, one per env" },
];
