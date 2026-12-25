import { describe, expect, it } from "vitest";
import type { RobotJoint } from "../shared/api";
import { actuatorManagers, defaultPose, groundHeight, saveDefaultPose } from "./pose";
import { testSpec } from "../shared/testSpec";

const joint = (name: string): RobotJoint => ({
  name,
  type: "revolute",
  link: "base",
  dofs: [0],
  limits: [[-1, 1]],
});
const joints = ["FL_hip", "FR_hip", "FL_knee", "FR_knee"].map(joint);

describe("the default pose", () => {
  it("gives each joint the value of the first pattern that matches it", () => {
    expect(defaultPose(testSpec(), joints)).toEqual({ FL_hip: 0.1, FR_hip: 0.1, FL_knee: 0.5, FR_knee: 0.5 });
  });

  it("changes a pattern's value when all its joints agree, and splits it up when they don't", () => {
    const spec = testSpec();
    const [actuators] = actuatorManagers(spec, joints);
    saveDefaultPose(spec, actuators, { FL_hip: 0.2, FR_hip: 0.2, FL_knee: 0.6, FR_knee: 0.7 });
    expect(spec.managers[0].args.default_pos).toEqual({ ".*_hip": 0.2, FL_knee: 0.6, FR_knee: 0.7 });
  });

  it("keeps a value's noise", () => {
    const spec = testSpec();
    spec.managers[0].args.default_pos = { ".*": { $obj: "NoisyValue", args: { value: 0.5, noise: 0.1 } } };
    const [actuators] = actuatorManagers(spec, joints);
    saveDefaultPose(spec, actuators, { FL_hip: 1, FR_hip: 1, FL_knee: 1, FR_knee: 1 });
    expect(spec.managers[0].args.default_pos).toEqual({ ".*": { $obj: "NoisyValue", args: { value: 1, noise: 0.1 } } });
  });
});

it("rounds the ground height up, but not for a measurement's last digits", () => {
  expect(groundHeight(0.4, 0.05)).toBe(0.35);
  expect(groundHeight(0.4, 0.0496)).toBe(0.351);
  // A robot already on the ground stays put when float32 rounding measures it slightly off
  expect(groundHeight(0.35, -1e-7)).toBe(0.35);
});
