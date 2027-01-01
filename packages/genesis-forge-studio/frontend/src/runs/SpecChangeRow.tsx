import { isPlainObject } from "../shared/json";
import type { SpecChange } from "./specChanges";

const valueText = (value: unknown) => (value === undefined ? "not set" : JSON.stringify(value));

/** One setting that changed. Something with settings of its own, like a reward, only says it was added or removed. */
export function SpecChangeRow({ change }: { change: SpecChange }) {
  const { setting, before, after } = change;
  const isAdded = before === undefined && isPlainObject(after);
  const isRemoved = after === undefined && isPlainObject(before);
  return (
    <li>
      <span className="mono">{setting}</span>
      {isAdded && <span className="spec-change-added">Added</span>}
      {isRemoved && <span className="spec-change-removed">Removed</span>}
      {!isAdded && !isRemoved && (
        <span className="spec-change-values mono">
          <ChangedValue value={before} />
          <span className="muted">→</span>
          <ChangedValue value={after} />
        </span>
      )}
    </li>
  );
}

/** A value, cut off after a few lines. Hovering shows all of it. */
function ChangedValue({ value }: { value: unknown }) {
  const text = valueText(value);
  return (
    <span className="spec-change-value" title={text}>
      {text}
    </span>
  );
}
