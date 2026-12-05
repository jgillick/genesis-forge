// The robot's starting pose: the joint positions an ActuatorManager's default_pos holds, and the
// height the robot is placed at
import type { RobotJoint, RobotPreview, SpecData } from "./api";
import { isPlainObject, tagOf } from "./spec";

// Saved values are rounded to this many places: a tenth of a milliradian, or of a millimetre
const PLACES = 4;

/** The joints a pose sets: the ones that turn or slide along one axis. */
export const movableJoints = (preview: RobotPreview): RobotJoint[] =>
  preview.joints.filter((j) => j.dofs.length === 1 && (j.type === "revolute" || j.type === "prismatic"));

/** A joint's range, or a turn or a metre each way for one without limits. */
export function jointRange(joint: RobotJoint): [number, number] {
  const fallback = joint.type === "prismatic" ? 1 : Math.PI;
  const [low, high] = joint.limits[0] ?? [null, null];
  return [low ?? -fallback, high ?? fallback];
}

/** Like genesis_forge.utils.name_matches: the exact name, or a regex matching all of it. */
function nameMatches(name: string, pattern: string): boolean {
  if (name === pattern) return true;
  try {
    return new RegExp(`^(?:${pattern})$`).test(name);
  } catch {
    return false;
  }
}

/** A key for one joint that can't match any other, in case its name has regex characters in it. */
const exactKey = (name: string) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

const round = (value: number) => Number(value.toFixed(PLACES));

/** A default_pos value as a number: a plain number, or a NoisyValue's value. */
function numberOf(value: unknown): number | null {
  if (typeof value === "number") return value;
  if (tagOf(value) === "$obj" && isPlainObject(value) && isPlainObject(value.args) && typeof value.args.value === "number") {
    return value.args.value;
  }
  return null;
}

/** The same kind of value with another number, keeping a NoisyValue's noise. */
function withNumber(value: unknown, number: number): unknown {
  if (typeof value === "number" || !isPlainObject(value) || !isPlainObject(value.args)) return number;
  return { ...value, args: { ...value.args, value: number } };
}

interface Actuators {
  index: number;
  id: string;
  /** The joints it manages, of those the pose can set */
  joints: string[];
  /** Its default_pos as ordered (pattern, value) entries */
  entries: [string, unknown][];
  /** Whether default_pos was one value for every joint, rather than a dict */
  single: boolean;
  /** Why the studio can't read its default_pos, if it can't */
  unreadable?: string;
}

/** Every ActuatorManager in the spec, with the joints it manages and its default_pos. */
export function actuatorManagers(spec: SpecData, joints: RobotJoint[]): Actuators[] {
  const result: Actuators[] = [];
  spec.managers.forEach((manager, index) => {
    if (manager.class !== "ActuatorManager") return;
    const raw = manager.args.joint_names ?? ".*";
    const patterns = (Array.isArray(raw) ? raw : [raw]).filter((p): p is string => typeof p === "string");
    const managed = joints.map((j) => j.name).filter((name) => patterns.some((p) => nameMatches(name, p)));
    const value = manager.args.default_pos;
    const single = !isPlainObject(value) || tagOf(value) !== null;
    const entries: [string, unknown][] =
      value === undefined || value === null ? [] : single ? [[".*", value]] : Object.entries(value as object);
    const unreadable = entries.find(([, v]) => numberOf(v) === null);
    result.push({
      index,
      id: manager.id,
      joints: managed,
      entries,
      single,
      unreadable: unreadable && `default_pos['${unreadable[0]}'] isn't a number or a NoisyValue`,
    });
  });
  return result;
}

/** Each joint's entry index in default_pos, as ActuatorManager assigns them: the first pattern to match wins. */
function claims(actuators: Actuators): Map<string, number> {
  const claimed = new Map<string, number>();
  for (const name of actuators.joints) {
    const i = actuators.entries.findIndex(([pattern]) => nameMatches(name, pattern));
    if (i >= 0) claimed.set(name, i);
  }
  return claimed;
}

/** The pose default_pos holds, for every movable joint. A joint it doesn't cover resets to 0. */
export function defaultPose(spec: SpecData, joints: RobotJoint[]): Record<string, number> {
  const pose: Record<string, number> = Object.fromEntries(joints.map((j) => [j.name, 0]));
  for (const actuators of actuatorManagers(spec, joints)) {
    for (const [name, i] of claims(actuators)) {
      pose[name] = numberOf(actuators.entries[i][1]) ?? 0;
    }
  }
  return pose;
}

/**
 * Write a pose into an ActuatorManager's default_pos, changing it as little as possible.
 *
 * A pattern keeps its place when every joint it covers has the same position, and gets that
 * position. Otherwise it's replaced, in place, by an entry per joint. Joints no pattern covers
 * get an entry of their own unless they're at 0, where ActuatorManager resets them anyway.
 */
export function saveDefaultPose(draft: SpecData, actuators: Actuators, pose: Record<string, number>): void {
  const claimed = claims(actuators);
  const entries: [string, unknown][] = [];
  actuators.entries.forEach(([pattern, value], i) => {
    const names = actuators.joints.filter((name) => claimed.get(name) === i);
    const values = names.map((name) => round(pose[name] ?? 0));
    if (!names.length) {
      entries.push([pattern, value]);
    } else if (values.every((v) => v === values[0])) {
      entries.push([pattern, withNumber(value, values[0])]);
    } else {
      names.forEach((name, j) => entries.push([exactKey(name), withNumber(value, values[j])]));
    }
  });
  for (const name of actuators.joints) {
    if (!claimed.has(name) && round(pose[name] ?? 0) !== 0) entries.push([exactKey(name), round(pose[name])]);
  }
  const args = draft.managers[actuators.index].args;
  args.default_pos = actuators.single && entries.length === 1 && entries[0][0] === ".*" ? entries[0][1] : Object.fromEntries(entries);
}

/** Every reset.position function in the managers, which place the robot again on each reset. */
function resetPositions(value: unknown, found: Record<string, unknown>[] = []): Record<string, unknown>[] {
  if (Array.isArray(value)) {
    value.forEach((v) => resetPositions(v, found));
  } else if (isPlainObject(value)) {
    if (value.$fn === "reset.position" && isPlainObject(value.args) && Array.isArray(value.args.position)) {
      found.push(value.args);
    }
    Object.values(value).forEach((v) => resetPositions(v, found));
  }
  return found;
}

/** How many reset.position functions place the robot, besides scene.robot.pos. */
export const countResetPositions = (spec: SpecData) => resetPositions(spec.managers).length;

/** Put the robot at height z, where the scene builds it and wherever a reset puts it back. */
export function setHeight(draft: SpecData, z: number): void {
  const [x, y] = draft.scene.robot.pos ?? [0, 0, 0];
  draft.scene.robot.pos = [x, y, z];
  for (const args of resetPositions(draft.managers)) {
    const position = args.position as number[];
    args.position = [position[0], position[1], z];
  }
}

/**
 * The height that puts the robot's lowest point on the ground, given where it is now. Rounded
 * up to the millimetre, so it starts just above the ground rather than in it.
 */
export function groundHeight(currentZ: number, lowest: number): number {
  return Math.ceil((currentZ - lowest) * 1000 - 1e-6) / 1000;
}
