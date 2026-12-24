// How the joint table and the joint inspector word values
import type { RobotJoint } from "../shared/api";
import { noisyArgs } from "./jointClaims";

const SETTING_DIGITS = 4;

function numberText(value: unknown): string {
  if (typeof value !== "number") return "…";
  const rounded = Number(value.toPrecision(SETTING_DIGITS));
  return String(rounded).replace("-", "−");
}

/** A value in a few characters, like "20", "20 ±0.02" or "−1 – 1". */
export function jointSettingText(value: unknown): string {
  if (typeof value === "number") return numberText(value);
  const isPair = Array.isArray(value) && value.length === 2;
  if (isPair) return `${numberText(value[0])} – ${numberText(value[1])}`;
  const noisy = noisyArgs(value);
  if (noisy) return `${numberText(noisy.value)} ±${numberText(noisy.noise)}`;
  return "…";
}

/** A joint's limits as text, like "−1 – 1", or "none". */
export function limitsText(joint: RobotJoint): string {
  const [low, high] = joint.limits[0] ?? [null, null];
  if (low === null && high === null) return "none";
  return jointSettingText([low ?? -Infinity, high ?? Infinity]);
}
