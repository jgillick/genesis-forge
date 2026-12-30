// The setting shown at the end of a row, like a reward's weight or the angle that ends an episode
import { timeRange } from "../pages/timelineLanes";
import { isPlainObject } from "../shared/json";
import type { SectionId } from "./parts";

export interface RowDetail {
  text: string;
  /** A reward is good, and a penalty is bad */
  tone?: "good" | "bad";
}

const WEIGHT_DIGITS = 4;

/** A reward's weight, with its sign, like "+0.5". */
export function rewardDetail(weight: unknown): RowDetail | null {
  if (typeof weight !== "number") return null;
  const rounded = String(Number(weight.toPrecision(WEIGHT_DIGITS)));
  return weight < 0 ? { text: rounded, tone: "bad" } : { text: `+${rounded}`, tone: "good" };
}

/**
 * The settings that say the most about what they're in, with the unit after each. The first one that's set is shown.
 */
const KEY_SETTINGS: [name: string, unit: string][] = [
  ["limit_angle", "°"],
  ["minimum_height", " m"],
  ["radius_range", " m"],
  ["range", ""],
];

const SHORT_DIGITS = 3;

const numberText = (value: number) => String(Number(value.toPrecision(SHORT_DIGITS)));

/** A number or a pair of them as text, like "0.12 to 0.26". Null for anything longer. */
function shortText(value: unknown): string | null {
  const isPair = Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");
  if (isPair) return value.map(numberText).join(" to ");
  return typeof value === "number" ? numberText(value) : null;
}

/** How often an interval event happens. The other events' sections say when they do. */
function eventDetail(section: SectionId, item: Record<string, unknown>): RowDetail | null {
  if (section !== "on_interval") return null;
  // An event without an interval only happens when code triggers it
  if (item.interval_range_s == null) return { text: "on trigger" };
  const isEveryStep = timeRange(item.interval_range_s)?.[1] === 0;
  return { text: isEveryStep ? "every step" : `every ${shortText(item.interval_range_s)} s` };
}

/** The most telling setting of an item, or of a manager that has no items. */
export function keySetting(section: SectionId, item: Record<string, unknown>): RowDetail | null {
  const isEvent = section.startsWith("on_");
  if (isEvent) return eventDetail(section, item);
  if (item.time_out === true) return { text: "time_out" };
  const call = isPlainObject(item.fn) ? item.fn : {};
  const args: Record<string, unknown> = isPlainObject(call.args) ? call.args : item;
  for (const [name, unit] of KEY_SETTINGS) {
    const text = shortText(args[name]);
    if (text !== null) return { text: `${text}${unit}` };
  }
  return null;
}

/** The main settings of a manager with a list of items, like "history of 3 steps · no noise". */
export function listDetail(type: string, args: Record<string, unknown>): RowDetail | null {
  switch (type) {
    case "observation": {
      const steps = Number(args.history_len ?? 1);
      const history = steps > 1 ? `history of ${steps} steps` : "no history";
      const noise = typeof args.noise === "number" && args.noise ? `noise of ${numberText(args.noise)}` : "no noise";
      return { text: `${history} · ${noise}` };
    }
    case "reward":
    case "termination":
      return { text: args.logging_enabled === false ? "not logged" : "logged" };
    case "event":
      return { text: args.debug_visualizer === true ? "debug visualizer on" : "debug visualizer off" };
    case "curriculum":
      return { text: args.enabled === false ? "off" : "on" };
    default:
      return null;
  }
}
