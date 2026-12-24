import { expect, it } from "vitest";
import type { ManagerInfo, RobotJoint, RobotPreview } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { actionColumn } from "./actionRange";

const actionClass = (...kinds: string[]): ManagerInfo => ({ type: "action", kinds, doc: "", params: {} });
const registry = testRegistry({
  ActuatorManager: { type: "actuator", kinds: ["ActuatorManager"], doc: "", params: {} },
  PositionActionManager: actionClass("PositionActionManager"),
  PositionWithinLimitsActionManager: actionClass("PositionWithinLimitsActionManager", "PositionActionManager"),
  TorqueActionManager: actionClass("TorqueActionManager"),
});
const knee: RobotJoint = { name: "knee", type: "revolute", link: "shin", dofs: [6], limits: [[-1, 1]] };
const preview: RobotPreview = { key: "robot", links: [], joints: [knee], sites: [], n_dofs: 7 };

/** What the column shows for the knee, whose default position is 0.5. */
function kneeText(className: string, args: Record<string, unknown>, maxForce?: number) {
  const spec = testSpec();
  const [actuators, action] = spec.managers;
  if (maxForce) actuators.args.max_force = maxForce;
  action.class = className;
  Object.assign(action.args, args);
  return actionColumn(action, spec, registry, preview)?.textFor(knee);
}

it("moves a position action around the default position, inside the joint's limits", () => {
  expect(kneeText("PositionActionManager", { scale: 0.25 })).toBe("0.25 – 0.75");
  expect(kneeText("PositionActionManager", { scale: 0.75 })).toBe("−0.25 – 1");
  expect(kneeText("PositionActionManager", { scale: 0.25, use_default_offset: false })).toBe("−0.25 – 0.25");
});

it("spans the joint's limits, narrowed by the soft limit", () => {
  expect(kneeText("PositionWithinLimitsActionManager", { soft_limit_scale_factor: 0.5 })).toBe("−0.5 – 0.5");
});

it("clips a torque to the actuators' max_force", () => {
  expect(kneeText("TorqueActionManager", { scale: 100 }, 20)).toBe("−20 – 20");
});

it("has no column for an actuator manager, or before the robot has loaded", () => {
  const spec = testSpec();
  expect(actionColumn(spec.managers[0], spec, registry, preview)).toBeNull();
  expect(actionColumn(spec.managers[1], spec, registry, null)).toBeNull();
});
