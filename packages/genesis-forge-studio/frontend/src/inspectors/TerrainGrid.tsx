import { useBuilder } from "../builder/BuilderContext";
import { Problems } from "../forms/Problems";
import { layoutOfTerrain, newCell, useEditLayout } from "./terrain";

interface TerrainGridProps {
  /** The selected cell */
  row: number;
  column: number;
  onSelect: (cell: [number, number]) => void;
}

/** The terrain's grid of subterrains, to select, add and remove cells. */
export function TerrainGrid({ row, column, onSelect }: TerrainGridProps) {
  const { spec } = useBuilder();
  const editLayout = useEditLayout();
  const { grid } = layoutOfTerrain(spec.scene);
  const hasSelected = grid[row]?.[column] !== undefined;
  const columnCount = Math.max(...grid.map((cells) => cells.length), 1);
  const cellCount = grid.flat().length;

  const removeSelected = () => {
    editLayout((draftLayout) => {
      draftLayout.grid[row].splice(column, 1);
      if (!draftLayout.grid[row].length) draftLayout.grid.splice(row, 1);
    });
    onSelect([0, 0]);
  };

  return (
    <>
      <h4>Grid</h4>
      <div className="terrain-grid" style={{ gridTemplateColumns: `repeat(${columnCount}, 1fr) auto` }}>
        {grid.map((cells, rowIndex) => (
          <div key={rowIndex} className="terrain-row" style={{ display: "contents" }}>
            {cells.map((cell, columnIndex) => {
              const isSelected = rowIndex === row && columnIndex === column;
              return (
                <button
                  key={columnIndex}
                  className={`terrain-cell${isSelected ? " selected" : ""}`}
                  aria-current={isSelected}
                  // Most cells can have the same type, so a screen reader needs the position too
                  aria-label={`${cell.type}, row ${rowIndex + 1}, column ${columnIndex + 1}`}
                  onClick={() => onSelect([rowIndex, columnIndex])}
                  title={String(cell.type)}
                >
                  {String(cell.type)}
                </button>
              );
            })}
            <button
              className="icon-button"
              aria-label={`Add a subterrain to row ${rowIndex + 1}`}
              title="Add a subterrain to this row"
              onClick={() =>
                editLayout((draftLayout) => {
                  draftLayout.grid[rowIndex].push(newCell());
                })
              }
            >
              +
            </button>
          </div>
        ))}
      </div>
      <Problems path="scene.terrain.grid" />
      <div className="row-actions">
        <button
          className="add-button"
          onClick={() =>
            editLayout((draftLayout) => {
              // Genesis Forge only builds a grid whose rows have the same length
              draftLayout.grid.push(Array.from({ length: columnCount }, newCell));
            })
          }
        >
          + Add a row
        </button>
        {hasSelected && cellCount > 1 && (
          <button className="add-button" onClick={removeSelected}>
            Remove selected
          </button>
        )}
      </div>
    </>
  );
}
