import type { Registry, SpecData } from "../shared/api";
import { managerType } from "../shared/managers";
import type { Selection } from "./selection";

const TERRAIN: Selection = { kind: "scene", part: "terrain" };

/** The selection whose settings to show. A terrain manager has none of its own: they're with the terrain's. */
export function pageSelection(selection: Selection, spec: SpecData | null, registry: Registry | null): Selection {
  if (!spec || selection?.kind !== "manager") return selection;
  const isTerrainManager = spec.managers.some(
    (manager) => manager.id === selection.id && managerType(registry, manager) === "terrain",
  );
  return isTerrainManager ? TERRAIN : selection;
}
