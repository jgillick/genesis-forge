import { useState } from "react";
import { useBuilder } from "../builder/BuilderContext";
import { LinkTree } from "./LinkTree";

interface LinkPanelProps {
  hidden: Set<string>;
  highlight: string[];
  onToggleHidden: (link: string) => void;
}

/** The size of the robot, and its links and sites as a list that opens on a click. */
export function LinkPanel({ hidden, highlight, onToggleHidden }: LinkPanelProps) {
  const { preview } = useBuilder();
  const [isOpen, setIsOpen] = useState(false);
  if (!preview) return null;
  const siteCount = preview.sites.length;

  return (
    <div className={`link-panel${isOpen ? " open" : ""}`}>
      <button className="panel-title as-button" aria-expanded={isOpen} onClick={() => setIsOpen(!isOpen)}>
        <span>
          {preview.links.length} links · {preview.n_dofs} dofs
          {siteCount > 0 && ` · ${siteCount} site${siteCount === 1 ? "" : "s"}`}
        </span>
        <span className="muted">{isOpen ? "Hide" : "Show"}</span>
      </button>
      {isOpen && <LinkTree preview={preview} hidden={hidden} highlight={highlight} onToggleHidden={onToggleHidden} />}
    </div>
  );
}
