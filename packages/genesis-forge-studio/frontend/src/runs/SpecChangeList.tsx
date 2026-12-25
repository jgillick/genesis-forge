import type { SpecChange } from "./specChanges";

// How many changes to list. The rest are only counted.
const MAX_CHANGES_LISTED = 12;

const valueText = (value: unknown) => (value === undefined ? "—" : JSON.stringify(value));

/** The values that have changed in the spec since a run trained it. */
export function SpecChangeList({ changes }: { changes: SpecChange[] }) {
  return (
    <ul className="spec-changes">
      {changes.slice(0, MAX_CHANGES_LISTED).map((change) => (
        <li key={change.path}>
          <span className="mono">{change.path}</span> <span className="mono muted">{valueText(change.before)}</span> →{" "}
          <span className="mono">{valueText(change.after)}</span>
        </li>
      ))}
      {changes.length > MAX_CHANGES_LISTED && <li className="muted">and {changes.length - MAX_CHANGES_LISTED} more</li>}
    </ul>
  );
}
