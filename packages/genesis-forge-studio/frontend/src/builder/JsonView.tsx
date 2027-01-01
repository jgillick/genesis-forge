// The spec as read-only JSON, the way the builder writes it to the file. You can read it, copy it,
// and check what a form sets.
import { useEffect, useMemo, useRef } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { useCopy } from "../shared/useCopy";
import type { SpecData } from "../shared/api";
import type { Selection } from "./selection";
import { HighlightedLine } from "./HighlightedLine";
import { formatJson, pathOf, standaloneJson } from "./jsonLines";

// How many lines to show above the marked part when scrolling to it
const LINES_ABOVE_MARKED = 3;

interface JsonViewProps {
  spec: SpecData;
  /** Where the spec is saved, shown as the title */
  file: string;
  /** What's open in the builder. Its lines are marked and scrolled to. */
  selection: Selection;
  /** Whether the spec has unsaved edits. The JSON includes them. */
  dirty: boolean;
  /** The note under the JSON, in place of the builder's */
  note?: string;
  onClose: () => void;
}

/** The two things you can copy: the selected part, or the whole spec */
type CopyTarget = "part" | "all";

export function JsonView({ spec, file, selection, dirty, note, onClose }: JsonViewProps) {
  const target = pathOf(selection, spec);
  // Compare the path as JSON, because every render makes a new list
  const targetJson = JSON.stringify(target);
  const { lines, range } = useMemo(() => formatJson(spec, JSON.parse(targetJson)), [spec, targetJson]);
  const { copy, copyLabel } = useCopy<CopyTarget>();

  // Scroll to the marked part, with a few lines above it to show where it is
  const firstMarkedLine = useRef<HTMLDivElement>(null);
  const firstMarked = range?.first;
  useEffect(() => {
    const line = firstMarkedLine.current;
    const body = line?.parentElement;
    if (line && body) body.scrollTop = line.offsetTop - body.offsetTop - LINES_ABOVE_MARKED * line.offsetHeight;
  }, [firstMarked]);

  const partText = range && standaloneJson(lines.slice(range.first, range.last + 1));
  const partName = selection?.kind === "manager" ? (selection.item ?? selection.id) : target?.join(".");
  const markedNote = selection
    ? "what's open in the builder is marked."
    : "open something in the builder to mark it here.";

  return (
    <Dialog label={`${file} as JSON`} className="json-view" onClose={onClose} closeOnBackdrop>
      <header className="modal-head">
        <h3>
          <span className="mono">{file}</span>
          {dirty && <span className="muted small"> · with unsaved edits</span>}
        </h3>
        <div className="json-actions">
          {partText && (
            <button className="button secondary" onClick={() => copy("part", partText)}>
              {copyLabel("part", `Copy ${partName}`)}
            </button>
          )}
          <button className="button secondary" onClick={() => copy("all", lines.join("\n") + "\n")}>
            {copyLabel("all", "Copy all")}
          </button>
          <button className="icon-button" aria-label="Close" onClick={onClose}>
            <CrossIcon />
          </button>
        </div>
      </header>
      <div className="json-body" role="region" aria-label="The JSON" tabIndex={0}>
        {lines.map((line, index) => {
          const isMarked = range !== null && index >= range.first && index <= range.last;
          return (
            <div
              key={index}
              ref={index === range?.first ? firstMarkedLine : undefined}
              className={`json-line${isMarked ? " marked" : ""}`}
            >
              <span className="json-no">{index + 1}</span>
              <span className="json-text">
                <HighlightedLine line={line} />
              </span>
            </div>
          );
        })}
      </div>
      <p className="muted small json-foot">{note ?? `Read only. The builder's forms write it; ${markedNote}`}</p>
    </Dialog>
  );
}
