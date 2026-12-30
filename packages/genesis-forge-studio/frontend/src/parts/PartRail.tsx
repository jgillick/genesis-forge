import { useBuilder } from "../builder/BuilderContext";
import type { NeededPart } from "./missingParts";
import { PartIcon } from "./PartIcon";
import { PARTS } from "./parts";
import type { PartId } from "./parts";
import { useProblemRows } from "./useProblemRows";

interface PartRailProps {
  /** The part in the panel, or null while the panel is closed */
  current: PartId | null;
  missing: NeededPart[];
}

/** The parts of the spec, down the side. Each opens in the panel, and the open one closes it. */
export function PartRail({ current, missing }: PartRailProps) {
  const { select } = useBuilder();
  const { partsWithProblems } = useProblemRows();
  return (
    <nav className="part-rail" aria-label="Parts">
      {PARTS.map(({ id, name }) => {
        const isOpen = id === current;
        const todo = missing.find((needed) => needed.part === id)?.todo;
        return (
          <button
            key={id}
            className="part-rail-button"
            aria-expanded={isOpen}
            title={todo}
            onClick={() => select(isOpen ? null : { kind: "part", part: id })}
          >
            <PartIcon part={id} />
            {name}
            {partsWithProblems.has(id) ? (
              <span className="dot status-failed" role="img" aria-label="Has problems" />
            ) : (
              todo && <span className="dot needed" role="img" aria-label={todo} />
            )}
          </button>
        );
      })}
    </nav>
  );
}
