import { useBuilder } from "../builder/BuilderContext";
import { movableJoints } from "../robot/pose";
import type { ManagerData, RobotJoint } from "../shared/api";
import { jointsOf } from "./joints";

/** The joints a manager's table lists, or null while the robot is loading. */
export function useManagerJoints(manager: ManagerData): RobotJoint[] | null {
  const { spec, registry, preview } = useBuilder();
  return preview && jointsOf(manager, spec, registry, movableJoints(preview));
}
