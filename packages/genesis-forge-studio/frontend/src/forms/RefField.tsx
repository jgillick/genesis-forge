import { useContext } from "react";
import { FormContext, useFieldLabel } from "./formContext";
import { isPlainObject } from "../shared/json";
import { fitsRef } from "../shared/refs";

/** A $ref, picked from the things in the spec that fit, with a button that goes to the one picked. */
export function RefField({
  allowed,
  value,
  onChange,
}: {
  /** The classes the $ref may point to. Empty allows any. */
  allowed: string[];
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { targets, open } = useContext(FormContext);
  const label = useFieldLabel();
  const currentId = isPlainObject(value) ? String(value.$ref ?? "") : "";
  const fitting = targets.filter((target) => fitsRef(target, allowed));
  const isMissing = currentId !== "" && !targets.some((target) => target.id === currentId);
  const select = (
    <select
      className="input ref"
      aria-label={label}
      value={currentId}
      onChange={(event) => onChange({ $ref: event.target.value })}
    >
      {!currentId && <option value="">Pick one…</option>}
      {isMissing && <option value={currentId}>{currentId} (missing)</option>}
      {fitting.map((target) => (
        <option key={target.id} value={target.id}>
          → {target.label ?? target.id}
          {target.about && ` · ${target.about}`}
        </option>
      ))}
    </select>
  );
  if (!open || !currentId || isMissing) return select;
  return (
    <div className="ref-field">
      {select}
      <button
        className="icon-button"
        title={`Go to ${currentId}`}
        aria-label={`Go to ${currentId}`}
        onClick={() => open(currentId)}
      >
        ↗
      </button>
    </div>
  );
}
