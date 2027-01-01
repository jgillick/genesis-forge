// Patterns that a field names joints or links with
import { fullMatch } from "../shared/names";

/** The pattern that matches every name */
export const EVERY_NAME = ".*";

/** The names a pattern matches. */
export const matching = (pattern: string, names: string[]) => names.filter((name) => fullMatch(pattern, name));

/** A tooltip with the names a pattern matches. Empty until the robot's names have loaded. */
export function matchTitle(pattern: string, names: string[]): string {
  if (!names.length) return "";
  const matched = matching(pattern, names);
  return matched.length ? `Matches ${matched.join(", ")}` : "Matches nothing";
}
