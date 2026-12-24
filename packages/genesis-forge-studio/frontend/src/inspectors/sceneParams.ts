// The scene's settings that the builder's forms show
import type { ParamInfo, Schema } from "../shared/api";
import { mapValues } from "../shared/json";
import { vector } from "../shared/schemas";

// Accepts any object. The server checks what's in it.
export const ANY_OBJECT_SCHEMA: Schema = { type: "object" };

/** Params with the server's default for each. They have none until the catalog has loaded. */
export function withDefaults(
  params: Record<string, ParamInfo>,
  defaults: object | undefined,
): Record<string, ParamInfo> {
  if (!defaults) return params;
  const defaultOf = new Map(Object.entries(defaults));
  return mapValues(params, (param, name) => ({ ...param, default: defaultOf.get(name) }));
}

/**
 * The settings of a scene that the registry doesn't describe, as params so ParamsForm can show them.
 * Their defaults come from the server, through withDefaults. RobotPicker sets the robot's file and
 * morph, so they aren't listed here.
 */
export const ROBOT_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3) },
  quat: { required: false, schema: vector(4) },
};
export const CAMERA_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3) },
  lookat: { required: false, schema: vector(3) },
  res: {
    required: false,
    schema: { type: "array", prefixItems: [{ type: "integer" }, { type: "integer" }] },
  },
  fov: { required: false, schema: { type: "number" } },
  follow_robot: { required: false, schema: { type: "boolean" } },
};

export const ENV_PARAMS: Record<string, ParamInfo> = {
  dt: { required: false, schema: { type: "number" } },
  max_episode_length_sec: {
    required: false,
    schema: { anyOf: [{ type: "number" }, { type: "null" }], "x-none-label": "No limit" },
    doc: "Leave it empty for episodes that only end on a termination.",
  },
  max_episode_random_scaling: { required: false, schema: { type: "number" } },
};
export const TRAINING_PARAMS: Record<string, ParamInfo> = {
  // rsl_rl is the only runner. List it so the form shows it as a known setting.
  runner: {
    required: false,
    schema: { enum: ["rsl_rl"] },
    doc: "The RL library that trains it. Only rsl_rl, for now.",
  },
  num_envs: { required: false, schema: { type: "integer" } },
  max_iterations: { required: false, schema: { type: "integer" } },
  video: {
    required: false,
    schema: {
      anyOf: [
        {
          type: "object",
          title: "recorded",
          properties: { every_n_iterations: { type: "integer" }, length_sec: { type: "number" } },
          required: ["every_n_iterations", "length_sec"],
        },
        { type: "null" },
      ],
    },
  },
  // TrainingSettings keeps this in the runner config, where rsl_rl reads it
  wandb_project: {
    required: false,
    schema: { type: "string" },
    doc: "Also log runs to this Weights & Biases project. Leave it empty to not use wandb. It needs the wandb package, and `wandb login` run once in a terminal.",
  },
};
