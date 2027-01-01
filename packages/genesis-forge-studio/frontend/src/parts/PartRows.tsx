import { useBuilder } from "../builder/BuilderContext";
import { DragHandle } from "./DragHandle";
import { PartRow } from "./PartRow";
import { canReorder, moveRow, rowsInSameList } from "./reorder";
import type { SpecRow } from "./specRows";
import { useProblemRows } from "./useProblemRows";
import { useRowDrag } from "./useRowDrag";

interface PartRowsProps {
  rows: SpecRow[];
  /** The key of the row that's open, if one is */
  openRow: string | null;
  isWide: boolean;
}

/** The rows of a list. The ones you can reorder have a handle to drag them by. */
export function PartRows({ rows, openRow, isWide }: PartRowsProps) {
  const { edit, registry } = useBuilder();
  const { rowsWithProblems } = useProblemRows();
  const { list, draggedKey, gap, startDrag, moveWithKeys } = useRowDrag(rows, (row, before) =>
    edit((draft) => moveRow(row, before, draft, registry)),
  );

  const dropClass = (index: number) => {
    if (gap === index) return "drop-before";
    const isAfterLast = gap === rows.length && index === rows.length - 1;
    return isAfterLast ? "drop-after" : "";
  };
  return (
    <div className={`part-rows${draggedKey ? " reordering" : ""}`} ref={list}>
      {rows.map((row, index) => {
        const sameList = canReorder(row) ? rowsInSameList(row, rows) : [];
        return (
          <PartRow
            key={row.key}
            row={row}
            isOpen={row.key === openRow}
            isWide={isWide}
            hasProblems={rowsWithProblems.has(row.key)}
            className={`${dropClass(index)}${row.key === draggedKey ? " dragged" : ""}`}
          >
            {sameList.length > 1 && (
              <DragHandle
                name={row.name}
                place={`${sameList.indexOf(row) + 1} of ${sameList.length}`}
                onPointerDown={(event) => startDrag(event, row)}
                onKeyDown={(event) => moveWithKeys(event, row)}
              />
            )}
          </PartRow>
        );
      })}
    </div>
  );
}
