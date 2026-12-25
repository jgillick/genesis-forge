// Which manager is open, and which of the builder's panels gets the most room
import type { ManagerData, ManagerInfo, Registry, Schema, SpecData } from "../shared/api";
import { hasJointPage } from "../inspectors/hasJointPage";
import { itemGroupsOf } from "../pages/items";
import { onTheRobot } from "./selection";
import type { Selection } from "./selection";

export interface OpenManager {
  /** Its place in the spec's managers */
  index: number;
  manager: ManagerData;
  /** What the catalog says about its class */
  info: ManagerInfo | undefined;
  /** The name of the item or joint that's open in it */
  item: string | null;
}

/** The selected manager, or null if the selection is something else or names a manager that's gone. */
export function openManagerOf(spec: SpecData, registry: Registry | null, selection: Selection): OpenManager | null {
  if (selection?.kind !== "manager") return null;
  const index = spec.managers.findIndex((manager) => manager.id === selection.id);
  if (index < 0) return null;
  const manager = spec.managers[index];
  return { index, manager, info: registry?.managers[manager.class], item: selection.item ?? null };
}

/** The schema of a command manager's ranges, which its page edits. Undefined for other managers. */
export const commandRangeSchema = ({ info }: OpenManager): Schema | undefined =>
  info?.type === "command" ? info.params.range?.schema : undefined;

/**
 * Whether a manager has a page in the middle: a table of items, a table of joints, or the ranges
 * of a command manager. The inspector then shows the open item, or else the manager's own settings.
 */
function hasPage(open: OpenManager, registry: Registry | null): boolean {
  const hasItems = itemGroupsOf(open.manager, registry).length > 0;
  return hasItems || hasJointPage(open.manager, registry) || Boolean(commandRangeSchema(open));
}

/** What gets the most room: the manager's page ("items"), the 3D view ("scene") or the settings ("editor"). */
export type Layout = "items" | "scene" | "editor";

interface LayoutOptions {
  open: OpenManager | null;
  registry: Registry | null;
  selection: Selection;
  /** Whether you've expanded the 3D view */
  pinned: boolean;
  inspectorOpen: boolean;
}

export function layoutOf({ open, registry, selection, pinned, inspectorOpen }: LayoutOptions): Layout {
  if (pinned) return "scene";
  const showsPage = open !== null && hasPage(open, registry);
  if (showsPage) return "items";
  // A contact manager has no page. Its links are shown on the robot.
  const isContactManager = open?.info?.type === "contact";
  const isInView = isContactManager || onTheRobot(selection);
  return isInView || !inspectorOpen ? "scene" : "editor";
}
