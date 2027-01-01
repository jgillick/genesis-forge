import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { Row } from "../forms/Row";
import { layoutOfTerrain, useEditLayout } from "./terrain";
import type { TerrainCell } from "./terrain";

/** The type and settings of one cell of the terrain grid. */
export function TerrainCellSettings({ row, column }: { row: number; column: number }) {
  const { spec, registry } = useBuilder();
  const editLayout = useEditLayout();
  const cell = layoutOfTerrain(spec.scene).grid[row]?.[column];
  if (!cell) return null;

  const { type, ...args } = cell;
  const subterrain = registry?.subterrains[String(type)];
  const setCell = (next: TerrainCell) =>
    editLayout(({ grid }) => {
      grid[row][column] = next;
    });

  return (
    <>
      <h4>Selected subterrain</h4>
      <Row label="type">
        <select
          className="input"
          aria-label="Subterrain type"
          value={String(type)}
          onChange={(event) => setCell({ type: event.target.value })}
        >
          {Object.keys(registry?.subterrains ?? {}).map((option) => (
            <option key={option}>{option}</option>
          ))}
        </select>
      </Row>
      {subterrain && (
        <ParamsForm
          params={subterrain.params}
          args={args}
          path={`scene.terrain.grid[${row}][${column}]`}
          onChange={(changedArgs) => setCell({ type, ...changedArgs })}
        />
      )}
    </>
  );
}
