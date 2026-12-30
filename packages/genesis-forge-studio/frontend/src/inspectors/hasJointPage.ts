import { perJointParams } from "../pages/joints";
import type { ManagerData, Registry } from "../shared/api";

/**
 * Whether a manager's settings have a table of joints: one that drives them, or an action manager with
 * settings per joint.
 */
export function hasJointPage(manager: ManagerData | undefined, registry: Registry | null) {
  const info = manager && registry?.managers[manager.class];
  if (!info) return false;
  return info.kinds.includes("ActuatorManager") || (info.type === "action" && perJointParams(info.params).length > 0);
}
