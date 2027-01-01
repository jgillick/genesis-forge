import { useBuilder } from "../builder/BuilderContext";
import type { ManagerData, SpecData } from "../shared/api";

/** One cell of the terrain's grid: a subterrain's type and its settings. */
export type TerrainCell = Record<string, unknown>;

export interface TerrainLayout {
  type: "layout";
  grid: TerrainCell[][];
  options?: Record<string, unknown>;
}

/** The subterrain a new cell of the terrain's grid starts as. */
export const newCell = (): TerrainCell => ({ type: "Flat" });

/**
 * Flat ground. The first subterrain is centered on the origin, where robots start, and is big
 * enough that they don't walk off its edge. The blank spec has the same terrain.
 */
const flatLayout = (): TerrainLayout => ({
  type: "layout",
  grid: [[newCell()]],
  options: { subterrain_size: [50, 50], pos: [-25, -25, 0] },
});

/** The spec's terrain as a layout. A spec written by hand can have a plane, which is shown as flat ground. */
export function layoutOfTerrain({ terrain }: SpecData["scene"]): TerrainLayout {
  return terrain.type === "layout" ? { ...terrain, type: "layout", grid: terrain.grid ?? [] } : flatLayout();
}

/** The arguments of a terrain manager that the terrain's layout already sets, so there's no need to show them. */
export function paramsFromLayout(manager: ManagerData, spec: SpecData): string[] {
  const { layout, terrain } = manager.args as { layout?: { $ref?: string }; terrain?: unknown };
  // A plane isn't a layout yet, so a manager that points to one has a problem to show
  const hasLayout = spec.scene.terrain.type === "layout";
  const usesLayout = hasLayout && layout?.$ref === "terrain_layout" && terrain === undefined;
  return usesLayout ? ["layout", "terrain"] : [];
}

/** Returns a function that changes the terrain's layout. A plane becomes a layout first. */
export function useEditLayout() {
  const { edit } = useBuilder();
  return (change: (draftLayout: TerrainLayout) => void) =>
    edit((draft) => {
      const layout = layoutOfTerrain(draft.scene);
      change(layout);
      draft.scene.terrain = layout;
    });
}

const isNumberList = (value: unknown): value is number[] =>
  Array.isArray(value) && value.every((item) => typeof item === "number");

/**
 * The changed options, with the first subterrain still centered on the origin if it was before its
 * size changed. The layout is placed by its corner, so a robot could otherwise start off the terrain.
 * An option that isn't set has its value from `defaults`.
 */
export function keepCentered(
  before: Record<string, unknown>,
  after: Record<string, unknown>,
  defaults: Record<string, unknown>,
): Record<string, unknown> {
  const { subterrain_size: oldSize, pos: oldPos } = { ...defaults, ...before };
  const { subterrain_size: newSize, pos: newPos } = { ...defaults, ...after };
  const areAllLists = isNumberList(oldSize) && isNumberList(oldPos) && isNumberList(newSize) && isNumberList(newPos);
  if (!areAllLists) return after;
  const wasCentered = oldSize.every((side, axis) => oldPos[axis] === -side / 2);
  const isMoved = oldPos.some((coordinate, axis) => coordinate !== newPos[axis]);
  if (!wasCentered || isMoved) return after;
  return { ...after, pos: [...newSize.map((side) => -side / 2), ...newPos.slice(newSize.length)] };
}
