import type { ReactNode } from "react";
import { FieldLabelContext } from "./formContext";
import { humanize } from "../shared/words";

/** A labelled row, for a setting the builder lays out itself. The inputs above use its label as their name. */
export function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  const labelText = humanize(label);
  return (
    <div className="param">
      <div className="param-name" title={hint ?? label}>
        <span>{labelText}</span>
      </div>
      <div className="param-value">
        <FieldLabelContext.Provider value={labelText}>{children}</FieldLabelContext.Provider>
      </div>
    </div>
  );
}
