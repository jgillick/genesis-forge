import { useBuilder } from "../builder/BuilderContext";

/** One cell of the terrain grid: a subterrain's type and its settings. */
export type TerrainCell = Record<string, unknown>;

/** The subterrain a new cell of the terrain grid starts as. */
export const newCell = (): TerrainCell => ({ type: "Flat" });

/** Returns a function that changes the terrain's grid of subterrains. */
export function useEditGrid() {
  const { edit } = useBuilder();
  return (change: (draftGrid: TerrainCell[][]) => void) =>
    edit((draft) => {
      change(draft.scene.terrain.grid!);
    });
}
