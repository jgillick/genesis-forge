import type { ManagerData, Registry } from "../shared/api";
import { countItemUses } from "../shared/refs";
import type { ItemPlace } from "../shared/refs";

/** Asks before removing an item that something else in the spec uses. Returns whether to go ahead. */
export function confirmRemoval(managers: ManagerData[], registry: Registry | null, item: ItemPlace): boolean {
  const uses = countItemUses(managers, registry, item);
  if (uses === 0) return true;
  const places = uses > 1 ? `${uses} other places` : "another place";
  return confirm(
    `'${item.name}' is used in ${places} in this experiment, which won't work without it. Remove it anyway?`,
  );
}
