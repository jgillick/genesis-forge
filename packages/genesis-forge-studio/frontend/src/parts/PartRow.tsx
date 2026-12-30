import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { partOfSection } from "./parts";
import { RowSettings } from "./RowSettings";
import type { SpecRow } from "./specRows";

interface PartRowProps {
  row: SpecRow;
  isOpen: boolean;
  hasProblems: boolean;
  /** Whether its settings show beside the list, rather than under the row */
  isWide: boolean;
  className: string;
  /** The handle to drag it by, if it has one */
  children: ReactNode;
}

/** One thing in the spec, with the first line of its docs. It opens to show its settings. */
export function PartRow({ row, isOpen, hasProblems, isWide, className, children }: PartRowProps) {
  const { select } = useBuilder();
  const { name, about, detail, selection, section } = row;
  // Something elsewhere can open it, like the search or a problem, while it's out of view
  const head = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (isOpen) head.current?.scrollIntoView({ block: "nearest" });
  }, [isOpen]);
  const toggle = () => select(isOpen && !isWide ? { kind: "part", part: partOfSection(section) } : selection);
  return (
    <div className={`part-row ${className}${isOpen ? " open" : ""}`}>
      {children}
      <button
        ref={head}
        className="part-row-head"
        aria-expanded={isWide ? undefined : isOpen}
        aria-current={(isWide && isOpen) || undefined}
        onClick={toggle}
      >
        {!isWide && <span className="caret" aria-hidden />}
        <span className="part-row-name">
          {name}
          {hasProblems && <span className="dot status-failed" role="img" aria-label="Has problems" />}
        </span>
        <span className={`part-row-detail ${detail?.tone ?? ""}`}>{detail?.text}</span>
        {/* In place, the settings start with the whole docstring */}
        {(isWide || !isOpen) && about && (
          <span className="part-row-about" title={about}>
            {about}
          </span>
        )}
      </button>
      {isOpen && !isWide && (
        <div className="part-row-body">
          <RowSettings selection={selection} />
        </div>
      )}
    </div>
  );
}
