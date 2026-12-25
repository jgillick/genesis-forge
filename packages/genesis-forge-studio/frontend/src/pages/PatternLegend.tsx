import type { PatternColours } from "./patternColours";

/** The name patterns a joint table's values are written for, each with its colour in the table. */
export function PatternLegend({ colours }: { colours: PatternColours }) {
  return (
    <div className="pattern-legend" title="The patterns the values are written for, coloured as they are in the table">
      {[...colours].map(([pattern, colour]) => (
        <span key={pattern} className="mono">
          <span className={`pattern-mark p${colour}`} />
          {pattern}
        </span>
      ))}
    </div>
  );
}
