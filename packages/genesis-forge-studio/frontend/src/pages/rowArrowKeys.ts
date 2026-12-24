import type { KeyboardEvent } from "react";

/** A table's key handler, which selects the row above or below with the up and down arrow keys. */
export function rowArrowKeys(rows: string[], selected: string | null, onSelect: (row: string) => void) {
  return (event: KeyboardEvent) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const index = selected ? rows.indexOf(selected) : -1;
    const lastIndex = rows.length - 1;
    const nextIndex = event.key === "ArrowDown" ? Math.min(index + 1, lastIndex) : Math.max(index - 1, 0);
    const nextRow = rows[nextIndex];
    if (nextRow) onSelect(nextRow);
  };
}
