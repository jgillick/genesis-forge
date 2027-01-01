import type { KeyboardEvent, PointerEvent } from "react";

interface DragHandleProps {
  name: string;
  /** Where the row is in its list, like "2 of 8" */
  place: string;
  onPointerDown: (event: PointerEvent) => void;
  onKeyDown: (event: KeyboardEvent) => void;
}

/** The dots beside a row, which you drag to reorder it. */
export function DragHandle({ name, place, onPointerDown, onKeyDown }: DragHandleProps) {
  return (
    <button
      className="drag-handle"
      title="Drag to reorder, or press the up and down arrow keys"
      aria-label={`Reorder ${name}, ${place}`}
      onPointerDown={onPointerDown}
      onKeyDown={onKeyDown}
    >
      <svg width="8" height="14" viewBox="0 0 8 14" fill="currentColor" aria-hidden>
        {[2, 7, 12].map((y) => (
          <g key={y}>
            <circle cx="1.75" cy={y} r="1.25" />
            <circle cx="6.25" cy={y} r="1.25" />
          </g>
        ))}
      </svg>
    </button>
  );
}
