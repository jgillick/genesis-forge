import { useBuilder } from "../builder/BuilderContext";
import { newCell, useEditGrid } from "./terrain";

interface TerrainGridProps {
  /** The selected cell */
  row: number;
  column: number;
  onSelect: (cell: [number, number]) => void;
}

/** The terrain's grid of subterrains, to select, add and remove cells. */
export function TerrainGrid({ row, column, onSelect }: TerrainGridProps) {
  const { spec } = useBuilder();
  const editGrid = useEditGrid();
  const grid = spec.scene.terrain.grid ?? [];
  const hasSelected = grid[row]?.[column] !== undefined;
  const columnCount = Math.max(...grid.map((cells) => cells.length), 1);
  const cellCount = grid.flat().length;

  const removeSelected = () => {
    editGrid((draftGrid) => {
      draftGrid[row].splice(column, 1);
      if (!draftGrid[row].length) draftGrid.splice(row, 1);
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
                  onClick={() => onSelect([rowIndex, columnIndex])}
                  title={`grid[${rowIndex}][${columnIndex}]`}
                >
                  {String(cell.type)}
                </button>
              );
            })}
            <button
              className="icon-button"
              aria-label={`Add a cell to grid[${rowIndex}]`}
              title="Add a cell to this row"
              onClick={() =>
                editGrid((draftGrid) => {
                  draftGrid[rowIndex].push(newCell());
                })
              }
            >
              +
            </button>
          </div>
        ))}
      </div>
      <div className="row-actions">
        <button
          className="add-button"
          onClick={() =>
            editGrid((draftGrid) => {
              draftGrid.push([newCell()]);
            })
          }
        >
          + Add a row
        </button>
        {hasSelected && cellCount > 1 && (
          <button className="add-button" onClick={removeSelected}>
            Remove grid[{row}][{column}]
          </button>
        )}
      </div>
    </>
  );
}
