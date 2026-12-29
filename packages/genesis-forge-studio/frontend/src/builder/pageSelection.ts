import type { Registry, SpecData } from "../shared/api";
import { managersFor, WORLD } from "./purposes";
import type { Selection } from "./selection";

const TERRAIN: Selection = { kind: "scene", part: "terrain" };

/** The selection whose page to show. A terrain manager has no page of its own: its settings are on the terrain's. */
export function pageSelection(selection: Selection, spec: SpecData | null, registry: Registry | null): Selection {
  if (!spec || selection?.kind !== "manager") return selection;
  const isTerrainManager = managersFor(WORLD, spec, registry).some((manager) => manager.id === selection.id);
  return isTerrainManager ? TERRAIN : selection;
}
