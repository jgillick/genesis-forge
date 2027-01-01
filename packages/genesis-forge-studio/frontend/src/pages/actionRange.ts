// What an action asks each joint for, worked out from the spec as the action managers do
import type { ManagerData, Registry, RobotJoint, RobotPreview, SpecData } from "../shared/api";
import { managerType } from "../shared/managers";
import { defaultPose, movableJoints } from "../robot/pose";
import { claimedNumber, claimedRange, claimFor } from "./jointClaims";
import type { Range } from "./jointClaims";
import { actuatorsOf } from "./joints";
import { jointSettingText } from "./jointText";

type ActionKind = "within limits" | "position" | "velocity" | "torque";

// The kind of action each class sends. A class that extends one of these sends the same kind.
const ACTION_KINDS: [className: string, kind: ActionKind][] = [
  // This comes before PositionActionManager, which it extends
  ["PositionWithinLimitsActionManager", "within limits"],
  ["PositionActionManager", "position"],
  ["VelocityActionManager", "velocity"],
  ["TorqueActionManager", "torque"],
];

/** What an action manager's actions set on the joints, or null if the studio doesn't know its class. */
function actionKind(manager: ManagerData, registry: Registry | null): ActionKind | null {
  const classNames = registry?.managers[manager.class]?.kinds ?? [];
  const match = ACTION_KINDS.find(([className]) => classNames.includes(className));
  return match ? match[1] : null;
}

/** A range made narrower around its middle, by the manager's soft_limit_scale_factor. */
function applySoftLimit(range: Range | null, manager: ManagerData): Range | null {
  if (!range) return null;
  const [low, high] = range;
  const setting = manager.args.soft_limit_scale_factor;
  const factor = typeof setting === "number" ? setting : 1;
  const middle = (low + high) / 2;
  const halfWidth = ((high - low) / 2) * factor;
  return [middle - halfWidth, middle + halfWidth];
}

const clamp = (value: number, [low, high]: Range) => Math.min(Math.max(value, low), high);

/** The range of an actuator's max_force, both ways. Null if the spec doesn't set it. */
function forceLimits(manager: ManagerData, spec: SpecData, joint: RobotJoint): Range | null {
  const actuators = actuatorsOf(manager, spec);
  // Without max_force, the simulator's own force range applies, which only a build knows
  const maxForce = claimedNumber(claimFor(actuators?.args.max_force, joint.name), null);
  const isKnown = maxForce !== null && Number.isFinite(maxForce);
  return isKnown ? [-Math.abs(maxForce), Math.abs(maxForce)] : null;
}

/**
 * What an action of −1 and an action of 1 ask a joint for, or null if the spec doesn't say. This
 * follows the action managers' own code:
 * - PositionWithinLimitsActionManager uses its limit setting, or else the joint's limits, made
 *   narrower by soft_limit_scale_factor. Nothing else changes the range.
 * - The others apply scale, then offset, then clip.
 * - A position manager's offset is the default position, unless use_default_offset is false. Its
 *   clip is the joint's limits if not set, and soft_limit_scale_factor makes it narrower.
 * - A torque manager's clip is its actuators' max_force if not set.
 */
function actionRange(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joint: RobotJoint,
  robotJoints: RobotJoint[],
): Range | null {
  const kind = actionKind(manager, registry);
  const claimOf = (param: string) => claimFor(manager.args[param], joint.name);
  const [lower, upper] = joint.limits[0] ?? [null, null];
  const jointLimits: Range | null = lower !== null && upper !== null ? [lower, upper] : null;
  if (kind === "within limits") {
    return applySoftLimit(claimedRange(claimOf("limit")) ?? jointLimits, manager);
  }

  const scale = claimedNumber(claimOf("scale"), 1);
  const usesDefaultPose = kind === "position" && manager.args.use_default_offset !== false;
  const offset = usesDefaultPose
    ? (defaultPose(spec, robotJoints)[joint.name] ?? 0)
    : claimedNumber(claimOf("offset"), 0);
  if (scale === null || offset === null) return null;

  let clip = claimedRange(claimOf("clip"));
  if (kind === "position") clip = applySoftLimit(clip ?? jointLimits, manager);
  if (kind === "torque") clip = clip ?? forceLimits(manager, spec, joint);
  const low = offset - Math.abs(scale);
  const high = offset + Math.abs(scale);
  return clip ? [clamp(low, clip), clamp(high, clip)] : [low, high];
}

/** The joint table's column for what an action of ±1 asks each joint for. */
export interface ActionColumn {
  title: string;
  /** What the column shows, as its heading's tooltip */
  tip: string;
  /** The range for a joint, like "−0.4 – 0.6", or null if the spec doesn't say */
  textFor: (joint: RobotJoint) => string | null;
}

const ACTION_COLUMN_TITLES: Record<ActionKind, string> = {
  "within limits": "Target at ±1",
  position: "Target at ±1",
  velocity: "Velocity at ±1",
  torque: "Torque at ±1",
};

/** The column for an action manager, or null for other managers and while the robot is loading. */
export function actionColumn(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
): ActionColumn | null {
  const isAction = managerType(registry, manager) === "action";
  const kind = actionKind(manager, registry);
  if (!isAction || !preview || !kind) return null;
  const tip =
    kind === "within limits"
      ? "What an action from −1 to 1 asks this joint for: its limits, narrowed by soft_limit_scale_factor"
      : "What an action from −1 to 1 asks this joint for, after its scale, offset and clip";
  const robotJoints = movableJoints(preview);
  const textFor = (joint: RobotJoint) => {
    const range = actionRange(manager, spec, registry, joint, robotJoints);
    return range && jointSettingText(range);
  };
  return { title: ACTION_COLUMN_TITLES[kind], tip, textFor };
}
