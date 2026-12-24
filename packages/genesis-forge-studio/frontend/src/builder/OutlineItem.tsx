import type { Selection } from "./selection";
import { useBuilder } from "./BuilderContext";

interface OutlineItemProps {
  /** What the button opens */
  target: Selection;
  label: string;
  /** Small text under the label, like a manager's id */
  detail?: string;
  hasProblems: boolean;
}

/** A button that opens one part of the spec. */
export function OutlineItem({ target, label, detail, hasProblems }: OutlineItemProps) {
  const { selection, select } = useBuilder();
  const isSelected = isOpen(target, selection);
  return (
    <button
      className={`outline-item${isSelected ? " selected" : ""}`}
      aria-current={isSelected || undefined}
      onClick={() => select(target)}
    >
      <span className="outline-label">{label}</span>
      {detail && <span className="outline-detail">{detail}</span>}
      {hasProblems && <span className="dot status-failed" role="img" aria-label="Has problems" title="Has problems" />}
    </button>
  );
}

function isOpen(target: Selection, selection: Selection): boolean {
  // A manager stays selected in the outline while one of its items is open
  if (target?.kind === "manager") return selection?.kind === "manager" && selection.id === target.id;
  return JSON.stringify(target) === JSON.stringify(selection);
}
