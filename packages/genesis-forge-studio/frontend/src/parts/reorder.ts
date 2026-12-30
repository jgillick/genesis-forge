// Changing the order of a spec's lists. The spec keeps each list as a dict, in the order it's shown.
import { itemGroupOf, itemsIn } from "../pages/items";
import type { Registry, SpecData } from "../shared/api";
import { moveKey } from "../shared/json";
import type { SpecRow } from "./specRows";

/** Whether a row is in a list that you can reorder, like a reward, and unlike a manager or the terrain. */
export function canReorder({ selection }: SpecRow): boolean {
  if (selection.kind === "manager") return Boolean(selection.item);
  return selection.kind === "sensor" || selection.kind === "object";
}

/**
 * The rows in the same list as this one, with this one. The rows of two managers can be shown
 * together, but each manager has a list of its own.
 */
export function rowsInSameList(row: SpecRow, rows: SpecRow[]): SpecRow[] {
  const managerOf = ({ selection }: SpecRow) => (selection.kind === "manager" ? selection.id : null);
  return rows.filter(
    (other) => canReorder(other) && other.selection.kind === row.selection.kind && managerOf(other) === managerOf(row),
  );
}

/** The dict of the spec that a row is in. */
function listOf({ selection }: SpecRow, spec: SpecData, registry: Registry | null): Record<string, unknown> {
  switch (selection.kind) {
    case "sensor":
      return spec.scene.sensors ?? {};
    case "object":
      return spec.scene.objects ?? {};
    case "manager": {
      const manager = spec.managers.find(({ id }) => id === selection.id);
      const group = itemGroupOf(manager, registry, selection.item ?? "");
      return manager && group ? itemsIn(manager, group.param) : {};
    }
    default:
      return {};
  }
}

/** Move a row in front of another one in its list, or to the end. This changes the spec itself. */
export function moveRow(row: SpecRow, before: SpecRow | null, spec: SpecData, registry: Registry | null) {
  const list = listOf(row, spec, registry);
  if (row.name in list) moveKey(list, row.name, before?.name ?? null);
}
