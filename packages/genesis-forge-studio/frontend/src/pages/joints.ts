// Which joints an actuator or action manager controls, and which of its settings are per joint
import type { ManagerData, ParamInfo, Registry, RobotJoint, SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { managerType } from "../shared/managers";
import { nameMatches } from "../shared/names";
import { ALL_JOINTS } from "./jointClaims";

/** The arguments that take a value per joint, as a dict from joint names or patterns to values. */
export function perJointParams(params: Record<string, ParamInfo>): string[] {
  const takesDict = ({ schema }: ParamInfo) => {
    const variants = schema.anyOf ?? [schema];
    return variants.some((variant) => variant.type === "object" && !variant.properties);
  };
  return Object.keys(params).filter((name) => takesDict(params[name]));
}

/** The joints whose names match a setting: one pattern or a list of them. It's every joint if not set. */
function matchingJoints(setting: unknown, joints: RobotJoint[]): RobotJoint[] {
  const listed = Array.isArray(setting) ? setting : [setting ?? ALL_JOINTS];
  const patterns = listed.filter((pattern): pattern is string => typeof pattern === "string");
  return joints.filter((joint) => patterns.some((pattern) => nameMatches(pattern, joint.name)));
}

/**
 * The joints a manager's table lists. For an actuator manager, that's the joints it drives. For an
 * action manager, it's the ones it picks from its actuator manager's joints.
 */
export function jointsOf(
  manager: ManagerData,
  spec: SpecData,
  registry: Registry | null,
  joints: RobotJoint[],
): RobotJoint[] {
  const isAction = managerType(registry, manager) === "action";
  if (!isAction) return matchingJoints(manager.args.joint_names, joints);
  const actuators = actuatorsOf(manager, spec);
  const actuatorJoints = actuators ? matchingJoints(actuators.args.joint_names, joints) : [];
  return matchingJoints(manager.args.actuator_joints, actuatorJoints);
}

/** The actuator manager an action manager sends its actions through. */
export function actuatorsOf(manager: ManagerData, spec: SpecData): ManagerData | undefined {
  const ref = manager.args.actuator_manager;
  const id = isPlainObject(ref) && typeof ref.$ref === "string" ? ref.$ref : null;
  if (id) return spec.managers.find((other) => other.id === id);
  // Without a reference, it uses the spec's only actuator manager
  return spec.managers.find((other) => other.class === "ActuatorManager");
}
