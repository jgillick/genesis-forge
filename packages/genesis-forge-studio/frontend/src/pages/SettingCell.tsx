import type { Claim } from "./jointClaims";
import { jointSettingText } from "./jointText";
import type { PatternColours } from "./patternColours";

interface SettingCellProps {
  /** What the setting gives the joint, or null if it gives it nothing */
  claim: Claim | null;
  /** The value the joint gets if the setting gives it nothing */
  defaultValue: unknown;
  colours: PatternColours;
}

/** A joint's value for one setting, with a mark in the colour of the pattern that set it. */
export function SettingCell({ claim, defaultValue, colours }: SettingCellProps) {
  if (!claim) {
    const hasDefault = defaultValue != null;
    return (
      <td
        className="num"
        title={hasDefault ? `Not set, so ${jointSettingText(defaultValue)}` : "Not set, so the robot's own"}
      >
        <span className="faint">{hasDefault ? jointSettingText(defaultValue) : "—"}</span>
      </td>
    );
  }
  const { pattern, value } = claim;
  return (
    <td className="num" title={pattern === null ? "Set for every joint" : `Set by ${pattern}`}>
      {pattern !== null && <span className={`pattern-mark p${colours.get(pattern)}`} />}
      {jointSettingText(value)}
    </td>
  );
}
