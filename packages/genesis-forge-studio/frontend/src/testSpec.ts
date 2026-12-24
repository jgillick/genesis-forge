// A small spec, the way the server sends one, for the tests to change
import type { SpecData } from "./api";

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
  } as unknown as SpecData;
}
