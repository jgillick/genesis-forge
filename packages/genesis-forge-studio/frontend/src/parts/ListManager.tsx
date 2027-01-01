import { useEffect, useRef } from "react";
import type { ReactNode } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { partOfSection } from "./parts";
import { RowSettings } from "./RowSettings";
import type { SpecRow } from "./specRows";

interface ListManagerProps {
  manager: SpecRow;
  /** What its items are. Left out when the part's name already says. */
  title?: string;
  isOpen: boolean;
  /** Whether its settings show beside the list, rather than under the heading */
  isWide: boolean;
  hasProblems: boolean;
  /** The buttons that add to its list */
  children: ReactNode;
}

/** The heading of a manager's list of items, with a button for the manager's own settings. */
export function ListManager({ manager, title, isOpen, isWide, hasProblems, children }: ListManagerProps) {
  const { select } = useBuilder();
  const { name, about, detail, selection, section } = manager;
  // Something elsewhere can open it, like the search or a problem, while it's out of view
  const head = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!isOpen) return;
    // The heading stays in view while its list scrolls, but the settings under it don't
    const opened = isWide ? head.current : head.current?.parentElement;
    opened?.scrollIntoView({ block: isWide ? "nearest" : "start" });
  }, [isOpen, isWide]);
  const toggle = () => select(isOpen && !isWide ? { kind: "part", part: partOfSection(section) } : selection);
  return (
    <>
      <header ref={head} className="part-section-head">
        {title && <h2>{title}</h2>}
        <p className="list-manager" title={about}>
          <span className="mono">{name}</span>
          {detail && ` · ${detail.text}`}
          {hasProblems && <span className="dot status-failed" role="img" aria-label="Has problems" />}
        </p>
        <div className="part-section-adds">
          <button
            className="list-settings"
            aria-label={`Settings of ${name}`}
            aria-expanded={isWide ? undefined : isOpen}
            aria-current={(isWide && isOpen) || undefined}
            onClick={toggle}
          >
            Settings
          </button>
          {children}
        </div>
      </header>
      {isOpen && !isWide && (
        <div className="part-row-body">
          <RowSettings selection={selection} />
        </div>
      )}
    </>
  );
}
