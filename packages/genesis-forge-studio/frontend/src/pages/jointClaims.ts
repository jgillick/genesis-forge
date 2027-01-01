// What a manager's setting gives each joint. A setting is one value for every joint, or a dict from
// name patterns to values.
import { isPlainObject, tagOf } from "../shared/json";
import { exactPattern, nameMatches } from "../shared/names";

/** The pattern that matches every joint. */
export const ALL_JOINTS = ".*";

export type Range = [low: number, high: number];

/** Whether a setting is a dict from joint names or patterns to values, rather than one value. */
export const isPerJoint = (value: unknown): value is Record<string, unknown> =>
  isPlainObject(value) && tagOf(value) === null;

/** The value and noise of a number with noise, or null for anything else. */
export function noisyArgs(value: unknown): Record<string, unknown> | null {
  const isObject = isPlainObject(value) && tagOf(value) === "$obj";
  return isObject && isPlainObject(value.args) ? value.args : null;
}

/** The value a setting gives a joint. */
export interface Claim {
  /** The pattern the value is written for, or null if one value is for every joint */
  pattern: string | null;
  value: unknown;
}

/** What a setting gives a joint. The first pattern that matches wins, as in assign_by_pattern. */
export function claimFor(setting: unknown, joint: string): Claim | null {
  if (setting === undefined || setting === null) return null;
  const hasPatterns = isPerJoint(setting);
  if (!hasPatterns) return { pattern: null, value: setting };
  const found = Object.entries(setting).find(([pattern]) => nameMatches(pattern, joint));
  if (!found) return null;
  const [pattern, value] = found;
  return { pattern, value };
}

/** A setting's number for a joint: `otherwise` if it isn't set, or null if it isn't a number. */
export function claimedNumber<Fallback>(claim: Claim | null, otherwise: Fallback): number | Fallback | null {
  if (!claim) return otherwise;
  const { value } = claim;
  if (typeof value === "number") return value;
  const noisy = noisyArgs(value);
  return typeof noisy?.value === "number" ? noisy.value : null;
}

/** A setting's range for a joint, or null if it isn't set or isn't a range. */
export function claimedRange(claim: Claim | null): Range | null {
  const value = claim?.value;
  const isRange = Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");
  return isRange ? (value as Range) : null;
}

/** A setting as a dict from patterns to values. One value for every joint becomes ".*". */
function asPatterns(setting: unknown): Record<string, unknown> {
  if (setting === undefined || setting === null) return {};
  return isPerJoint(setting) ? setting : { [ALL_JOINTS]: setting };
}

/** The setting with another value for every joint that shares the claim. */
export function withSharedValue(setting: unknown, claim: Claim, value: unknown): unknown {
  const { pattern } = claim;
  const hasPatterns = pattern !== null && isPerJoint(setting);
  return hasPatterns ? { ...setting, [pattern]: value } : value;
}

/** The setting with a value for one joint alone. It goes first, because the first pattern that matches a joint wins. */
export const withOwnValue = (setting: unknown, joint: string, value: unknown): Record<string, unknown> => ({
  [exactPattern(joint)]: value,
  ...asPatterns(setting),
});

/** The setting without the joint's own value. It's undefined if that was the setting's only value. */
export function withoutOwnValue(setting: unknown, joint: string): unknown {
  const { [exactPattern(joint)]: _, [joint]: __, ...others } = asPatterns(setting);
  const patterns = Object.keys(others);
  if (!patterns.length) return undefined;
  // One value for every joint is written without a pattern
  const isForAll = patterns.length === 1 && patterns[0] === ALL_JOINTS;
  return isForAll ? others[ALL_JOINTS] : others;
}
