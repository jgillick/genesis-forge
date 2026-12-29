// How the item table words an item's settings
import { isPlainObject, tagOf } from "../shared/json";
import { itemFunction } from "./items";

const SETTING_DIGITS = 3;

const numberText = (value: unknown) =>
  typeof value === "number" ? String(Number(value.toPrecision(SETTING_DIGITS))) : JSON.stringify(value);

/** An item's setting in a few characters, like "0.1" or "0.5 – 1.2". */
export function itemSettingText(value: unknown): string {
  if (value === null) return "none";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") return numberText(value);
  if (typeof value === "string") return value;
  const isList = Array.isArray(value);
  if (isList) {
    const parts = value.map(numberText);
    return parts.length === 2 ? parts.join(" – ") : parts.join(", ");
  }
  const tagged = isPlainObject(value) ? value : {};
  const tag = tagOf(tagged);
  if (tag === "$ref") {
    // A manager's condition can have arguments, like "→ velocity_command.when_moving: threshold 0.1"
    const { summary } = itemFunction({ fn: tagged });
    const target = `→ ${String(tagged.$ref)}`;
    return summary ? `${target}: ${summary}` : target;
  }
  if (tag === "$fn") {
    // A curriculum's condition, like "reward_at_least: reward height · threshold 0.5"
    const { short, summary } = itemFunction({ fn: tagged });
    return summary ? `${short}: ${summary}` : short;
  }
  const args = tagged.args;
  const hasArgs = tag === "$obj" && isPlainObject(args);
  // A NoisyValue's arguments are its value and noise, like "0.5 ± 0.1"
  if (hasArgs) return Object.values(args).map(numberText).join(" ± ");
  return "…";
}
