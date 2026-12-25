// Values that can be set for every joint at once, or for each joint
import type { Schema } from "../shared/api";

/** What each line of per-joint values holds: a number that can have noise, a plain number, or a low and high. */
export type Cell = "noisy" | "number" | "range";

const isNoisyValue = (schema: Schema) => schema["x-obj"] === "NoisyValue";

/** Whether a schema is a pair of numbers, like (low, high). */
function isRange(schema: Schema | undefined): boolean {
  if (schema?.type !== "array" || schema.prefixItems?.length !== 2) return false;
  return schema.prefixItems.every((item) => item.type === "number");
}

/**
 * How to edit a value that can be set for every joint at once: what it holds, and whether it can
 * also be a dict from joint names or patterns to values. Null for any other schema.
 */
export function perNameShape(schema: Schema): { cell: Cell; perName: boolean } | null {
  const variants = (schema.anyOf ?? []).filter((variant) => variant.type !== "null");
  const dict = variants.find((variant) => variant.type === "object" && !variant.properties);
  const single = variants.filter((variant) => variant !== dict);

  const takesNumber = variants.some((variant) => variant.type === "number");
  const takesNoise = variants.some(isNoisyValue);
  if (takesNumber && takesNoise) {
    const takesMore = single.some((variant) => variant.type !== "number" && !isNoisyValue(variant));
    return takesMore ? null : { cell: "noisy", perName: Boolean(dict) };
  }

  // A dict whose values are the same kind as the single value holds one value per joint
  if (!dict || single.length !== 1) return null;
  const dictValue = typeof dict.additionalProperties === "object" ? dict.additionalProperties : undefined;
  if (single[0].type === "number" && dictValue?.type === "number") return { cell: "number", perName: true };
  const bothRanges = isRange(single[0]) && isRange(dictValue);
  return bothRanges ? { cell: "range", perName: true } : null;
}

/** The value a new line starts with. */
export const blankCell = (cell: Cell) => (cell === "range" ? [-1, 1] : 0);
