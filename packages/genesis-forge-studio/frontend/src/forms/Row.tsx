import type { ReactNode } from "react";
import { FieldLabelContext } from "./formContext";
import { useSearchedFor } from "./useSearchedFor";
import { humanize } from "../shared/words";

interface RowProps {
  label: string;
  children: ReactNode;
  hint?: string;
  /** The path of the setting, if the search can go to it */
  path?: string;
}

/** A labelled row, for a setting the builder lays out itself. The inputs above use its label as their name. */
export function Row({ label, children, hint, path }: RowProps) {
  const { ref, isSearchedFor } = useSearchedFor(path);
  const labelText = humanize(label);
  return (
    <div ref={ref} className={`param${isSearchedFor ? " found" : ""}`}>
      <div className="param-name" title={hint ?? label}>
        <span>{labelText}</span>
      </div>
      <div className="param-value">
        <FieldLabelContext.Provider value={labelText}>{children}</FieldLabelContext.Provider>
      </div>
    </div>
  );
}
