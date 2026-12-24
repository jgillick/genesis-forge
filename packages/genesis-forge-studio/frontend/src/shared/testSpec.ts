// A small spec and catalog for the tests, in the form the server sends
import type { Registry, SpecData } from "./api";

export function testSpec(): SpecData {
  return {
    schema_version: 1,
    name: "walk",
    imports: [],
    env: {},
    scene: {
      robot: { file: "go2.urdf", morph: "URDF", pos: [0, 0, 0.4] },
      terrain: { type: "plane" },
      sensors: { imu: { type: "IMU" } },
      objects: { boxes: { shape: "Box", count: 30 } },
    },
    managers: [
      {
        id: "actuators",
        class: "ActuatorManager",
        args: { joint_names: ".*", default_pos: { ".*_hip": 0.1, ".*": 0.5 } },
      },
      { id: "action", class: "PositionActionManager", args: { actuator_manager: { $ref: "actuators" } } },
      {
        id: "rewards",
        class: "RewardManager",
        args: { cfg: { height: { weight: -1, fn: { $fn: "rewards.base_height" } } } },
      },
    ],
    training: { num_envs: 4096, max_iterations: 500, cfg: {} },
  };
}

/** A catalog with the managers you give it, and nothing else but the server's defaults. */
export function testRegistry(managers: Registry["managers"]): Registry {
  return {
    managers,
    functions: {},
    values: {},
    subterrains: {},
    defaults: {
      env: { max_episode_length_sec: 20 },
      robot: { pos: [0, 0, 0], quat: [1, 0, 0, 0] },
      terrain: { type: "plane" },
      camera: { fov: 40 },
      training: { num_envs: 4096, max_iterations: 500 },
      object: {
        shape: "Box",
        size: [0.1, 0.1, 0.1],
        radius: 0.05,
        height: 0.1,
        count: 1,
        pos: null,
        fixed: false,
        colors: [],
      },
    },
    object_shapes: [
      { name: "Box", sizes: ["size"] },
      { name: "Sphere", sizes: ["radius"] },
      { name: "Cylinder", sizes: ["radius", "height"] },
    ],
  };
}
