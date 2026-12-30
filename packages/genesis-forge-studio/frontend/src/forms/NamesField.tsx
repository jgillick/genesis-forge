import { useContext } from "react";
import { CrossIcon } from "../shared/CrossIcon";
import { NamePicker } from "./NamePicker";
import { FormContext, pointing } from "./formContext";
import type { NameTarget } from "./formContext";
import { EVERY_NAME, matchTitle, matching } from "./namePatterns";
import { fullMatch } from "../shared/names";

/** The patterns in a value that can be one pattern or a list of them. */
function patternsOf(value: unknown): string[] {
  if (typeof value === "string") return [value];
  return Array.isArray(value) ? value.filter((item) => typeof item === "string") : [];
}

/** A list of joint or link names, or patterns for them. */
export function NamesField({
  kind,
  value,
  onChange,
  nullable,
}: {
  kind: NameTarget["kind"];
  value: unknown;
  onChange: (value: unknown) => void;
  /** Whether to write an empty list as None */
  nullable: boolean;
}) {
  const { names, pointAt } = useContext(FormContext);
  const allNames = names?.[kind] ?? [];
  const patterns = patternsOf(value);
  const covered = allNames.filter((name) => patterns.some((pattern) => fullMatch(pattern, name)));
  const coversAll = covered.length === allNames.length;

  const setPatterns = (newPatterns: string[]) => {
    const isNone = nullable && newPatterns.length === 0;
    onChange(isNone ? null : newPatterns);
  };

  return (
    <div className="names-field" {...pointing(pointAt, { kind, patterns })}>
      <div className="chips">
        {patterns.map((pattern) => (
          <span
            key={pattern}
            className="chip"
            title={matchTitle(pattern, allNames)}
            onMouseEnter={() => pointAt?.("hover", { kind, patterns: [pattern] })}
            // The pointer is still over the field, so show all of the field's names again
            onMouseLeave={() => pointAt?.("hover", { kind, patterns })}
          >
            <span className="mono">{pattern === EVERY_NAME ? `every ${kind}` : pattern}</span>
            {allNames.length > 0 && <span className="match-count">{matching(pattern, allNames).length}</span>}
            <button
              aria-label={`Remove ${pattern}`}
              onClick={() => setPatterns(patterns.filter((other) => other !== pattern))}
            >
              <CrossIcon />
            </button>
          </span>
        ))}
        <NamePicker
          kind={kind}
          names={allNames}
          taken={patterns}
          covered={covered}
          onPick={(pattern) => setPatterns([...patterns, pattern])}
          title={`Add ${kind}s`}
        />
      </div>
      {allNames.length > 0 && (
        <p className="muted small">
          {coversAll ? `All ${allNames.length} ${kind}s` : `${covered.length} of ${allNames.length} ${kind}s`}
          {covered.length > 0 && !coversAll && `: ${covered.join(", ")}`}
        </p>
      )}
    </div>
  );
}
