// The robot's starting pose: the joint positions an ActuatorManager's default_pos holds, and the
// height the robot is placed at
import type { RobotJoint, RobotPreview, SpecData } from "../shared/api";
import { isPlainObject, tagOf } from "../shared/json";
import { exactPattern, nameMatches } from "../shared/names";

export type RobotSection = SpecData["scene"]["robot"];
/** Joint positions by joint name, in radians or metres */
export type JointPositions = Record<string, number>;

// Joint positions are rounded to this many decimal places: a tenth of a milliradian, or of a millimetre
const POSITION_PLACES = 4;

// How far a joint without limits can be moved each way
const UNLIMITED_TURN_RAD = Math.PI;
const UNLIMITED_SLIDE_M = 1;

// The pattern that matches every joint
const ALL_JOINTS = ".*";

const MM_PER_M = 1000;
// Height differences smaller than this are float32 rounding in Genesis's measurement
const MEASUREMENT_NOISE_MM = 1e-3;

/** The joints a pose sets: the ones that turn or slide along one axis. */
export const movableJoints = (preview: RobotPreview): RobotJoint[] =>
  preview.joints.filter(
    (joint) => joint.dofs.length === 1 && (joint.type === "revolute" || joint.type === "prismatic"),
  );

/** The lowest and highest position of a joint. A joint without limits gets half a turn, or a metre, each way. */
export function jointRange(joint: RobotJoint): [number, number] {
  const fallback = joint.type === "prismatic" ? UNLIMITED_SLIDE_M : UNLIMITED_TURN_RAD;
  const [low, high] = joint.limits[0] ?? [null, null];
  return [low ?? -fallback, high ?? fallback];
}

/** A joint position, rounded as default_pos keeps it. */
export const roundPosition = (value: number) => Number(value.toFixed(POSITION_PLACES));

/** A default_pos value as a number: a plain number, or a NoisyValue's value. Null for anything else. */
function numberOf(value: unknown): number | null {
  if (typeof value === "number") return value;
  const isTaggedObject = isPlainObject(value) && tagOf(value) === "$obj";
  if (!isTaggedObject) return null;
  const args = isPlainObject(value.args) ? value.args : {};
  return typeof args.value === "number" ? args.value : null;
}

/** The same kind of value with another number. A NoisyValue keeps its noise. */
function withNumber(value: unknown, number: number): unknown {
  const args = isPlainObject(value) ? value.args : undefined;
  const hasArgs = isPlainObject(value) && isPlainObject(args);
  if (!hasArgs) return number;
  return { ...value, args: { ...args, value: number } };
}

interface Actuators {
  /** The manager's place in the spec's list of managers */
  index: number;
  id: string;
  /** The movable joints the manager drives */
  joints: string[];
  /** The manager's default_pos as ordered (pattern, value) entries */
  entries: [string, unknown][];
  /** Whether default_pos was one value for every joint, rather than a dict */
  single: boolean;
  /** Why the studio can't read default_pos, if it can't */
  unreadable?: string;
}

/** A default_pos as ordered (pattern, value) entries. One value for every joint becomes one entry. */
function defaultPosEntries(defaultPos: unknown, single: boolean): [string, unknown][] {
  if (defaultPos === undefined || defaultPos === null) return [];
  if (single) return [[ALL_JOINTS, defaultPos]];
  return Object.entries(defaultPos);
}

/** Every ActuatorManager in the spec, with the joints it manages and its default_pos. */
export function actuatorManagers(spec: SpecData, joints: RobotJoint[]): Actuators[] {
  const result: Actuators[] = [];
  spec.managers.forEach((manager, index) => {
    if (manager.class !== "ActuatorManager") return;

    const jointNames = manager.args.joint_names ?? ALL_JOINTS;
    const jointNamesList: unknown[] = Array.isArray(jointNames) ? jointNames : [jointNames];
    const patterns = jointNamesList.filter((pattern) => typeof pattern === "string");
    const managedNames = joints
      .map((joint) => joint.name)
      .filter((name) => patterns.some((pattern) => nameMatches(pattern, name)));

    const defaultPos = manager.args.default_pos;
    const single = !isPlainObject(defaultPos) || tagOf(defaultPos) !== null;
    const entries = defaultPosEntries(defaultPos, single);
    const unreadableEntry = entries.find(([, value]) => numberOf(value) === null);

    result.push({
      index,
      id: manager.id,
      joints: managedNames,
      entries,
      single,
      unreadable: unreadableEntry && `default_pos['${unreadableEntry[0]}'] isn't a number or a NoisyValue`,
    });
  });
  return result;
}

/**
 * The index of the default_pos entry that sets each joint. The first pattern to match a joint sets
 * it, as in ActuatorManager. Joints that no pattern matches are left out.
 */
function entryIndexByJoint(actuators: Actuators): Map<string, number> {
  const indexByJoint = new Map<string, number>();
  for (const name of actuators.joints) {
    const entryIndex = actuators.entries.findIndex(([pattern]) => nameMatches(pattern, name));
    if (entryIndex >= 0) indexByJoint.set(name, entryIndex);
  }
  return indexByJoint;
}

/** The pose default_pos holds, for every movable joint. A joint that default_pos doesn't cover resets to 0. */
export function defaultPose(spec: SpecData, joints: RobotJoint[]): JointPositions {
  const pose: JointPositions = Object.fromEntries(joints.map((joint) => [joint.name, 0]));
  for (const actuators of actuatorManagers(spec, joints)) {
    for (const [name, entryIndex] of entryIndexByJoint(actuators)) {
      const [, value] = actuators.entries[entryIndex];
      pose[name] = numberOf(value) ?? 0;
    }
  }
  return pose;
}

/**
 * Write a pose into an ActuatorManager's default_pos, changing it as little as possible.
 *
 * A pattern keeps its place when every joint it covers has the same position, and gets that
 * position. Otherwise an entry per joint replaces the pattern, in the same place. A joint that no
 * pattern covers gets a new entry, unless the joint is at 0, where ActuatorManager resets it anyway.
 */
export function saveDefaultPose(draft: SpecData, actuators: Actuators, pose: JointPositions): void {
  const indexByJoint = entryIndexByJoint(actuators);
  const positionOf = (name: string) => roundPosition(pose[name] ?? 0);
  const entries: [string, unknown][] = [];

  actuators.entries.forEach(([pattern, value], entryIndex) => {
    const names = actuators.joints.filter((name) => indexByJoint.get(name) === entryIndex);
    if (!names.length) {
      entries.push([pattern, value]);
      return;
    }
    const sharedPosition = positionOf(names[0]);
    const allAgree = names.every((name) => positionOf(name) === sharedPosition);
    if (allAgree) {
      entries.push([pattern, withNumber(value, sharedPosition)]);
      return;
    }
    for (const name of names) {
      entries.push([exactPattern(name), withNumber(value, positionOf(name))]);
    }
  });

  const uncovered = actuators.joints.filter((name) => !indexByJoint.has(name));
  for (const name of uncovered) {
    const position = positionOf(name);
    if (position !== 0) entries.push([exactPattern(name), position]);
  }

  // Write one value for every joint back as one value, not as a dict
  const staysSingle = actuators.single && entries.length === 1 && entries[0][0] === ALL_JOINTS;
  draft.managers[actuators.index].args.default_pos = staysSingle ? entries[0][1] : Object.fromEntries(entries);
}

/** The height the spec places the robot at. */
export const heightOf = (robot: RobotSection) => robot.pos?.[2] ?? 0;

/** Put the robot at height z, where the scene builds it and where a reset puts it back. */
export function setHeight(draft: SpecData, z: number): void {
  const [x, y] = draft.scene.robot.pos ?? [0, 0, 0];
  draft.scene.robot.pos = [x, y, z];
}

/**
 * The height that puts the robot's lowest point on the ground, given the robot's height now.
 *
 * The height is rounded up to the millimetre, so the robot starts just above the ground and not in
 * it. Measurement noise is taken off before rounding. Without that, a robot already on the ground
 * could move up a millimetre every time.
 */
export function groundHeight(currentZ: number, lowest: number): number {
  const heightMm = (currentZ - lowest) * MM_PER_M;
  return Math.ceil(heightMm - MEASUREMENT_NOISE_MM) / MM_PER_M;
}
