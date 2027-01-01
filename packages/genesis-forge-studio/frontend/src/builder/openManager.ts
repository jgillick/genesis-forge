import type { ManagerData, ManagerInfo, Registry, Schema, SpecData } from "../shared/api";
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

/** The schema of a command manager's ranges, which have a form of their own. Undefined for other managers. */
export const commandRangeSchema = ({ info }: OpenManager): Schema | undefined =>
  info?.type === "command" ? info.params.range?.schema : undefined;
