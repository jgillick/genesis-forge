import type { Registry } from "../shared/api";
import type { PartId, SectionId } from "./parts";
import type { SpecRow } from "./specRows";

export interface NeededPart {
  part: PartId;
  /** The section to fill in. Any of a part's own sections count, but a new spec shows the first. */
  section: SectionId;
  /** What to do about it */
  todo: string;
}

/**
 * What a spec needs before it can train. Training fails without observations or actions, and learns
 * nothing without rewards.
 */
const NEEDED: (NeededPart & { filledBy: SectionId[] })[] = [
  { part: "observations", section: "observations", todo: "Add an observation", filledBy: ["observations"] },
  { part: "actuators", section: "actions", todo: "Add an action manager", filledBy: ["actions"] },
  { part: "rewards", section: "rewards", todo: "Add a reward", filledBy: ["rewards"] },
];

/** The needed parts with nothing in them. A manager with an empty list counts as nothing. */
export function missingParts(rows: SpecRow[], registry: Registry | null): NeededPart[] {
  // Without the catalog, no manager's type is known, so none can be called missing
  if (!registry) return [];
  return NEEDED.filter(({ filledBy }) => !rows.some((row) => !row.isList && filledBy.includes(row.section)));
}
