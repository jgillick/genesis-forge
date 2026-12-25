import type { ManagerData } from "../shared/api";
import { isPerJoint } from "./jointClaims";

// How many pattern colours styles.css has. After that many patterns, the colours repeat.
const PATTERN_COLOURS = 8;

/** A colour number for each pattern in some of a manager's settings. */
export type PatternColours = Map<string, number>;

/** A colour number for each pattern. A pattern has the same colour in every column. */
export function patternColours(manager: ManagerData, params: string[]): PatternColours {
  const settings = params.map((param) => manager.args[param]);
  // A Set keeps each pattern once, in the order they first appear
  const patterns = new Set(settings.filter(isPerJoint).flatMap((setting) => Object.keys(setting)));
  return new Map([...patterns].map((pattern, index) => [pattern, index % PATTERN_COLOURS]));
}
