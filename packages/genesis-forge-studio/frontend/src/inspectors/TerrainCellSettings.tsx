import { useBuilder } from "../builder/BuilderContext";
import { ParamsForm } from "../forms/ParamsForm";
import { Row } from "../forms/Row";
import { useEditGrid } from "./terrain";
import type { TerrainCell } from "./terrain";

/** The type and settings of one cell of the terrain grid. */
export function TerrainCellSettings({ row, column }: { row: number; column: number }) {
  const { spec, registry } = useBuilder();
  const editGrid = useEditGrid();
  const cell = spec.scene.terrain.grid?.[row]?.[column];
  if (!cell) return null;

  const name = `grid[${row}][${column}]`;
  const { type, ...args } = cell;
  const subterrain = registry?.subterrains[String(type)];
  const setCell = (next: TerrainCell) =>
    editGrid((draftGrid) => {
      draftGrid[row][column] = next;
    });

  return (
    <>
      <h4>{name}</h4>
      <Row label="type">
        <select
          className="input"
          aria-label={`Type of ${name}`}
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
          path={`scene.terrain.${name}`}
          onChange={(changedArgs) => setCell({ type, ...changedArgs })}
        />
      )}
    </>
  );
}
