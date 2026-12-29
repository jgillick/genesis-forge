// The variants of an anyOf schema: which ones to offer, and which one a value is
import type { Schema } from "../shared/api";
import { tagOf } from "../shared/json";
import { isNullType, isNumeric, matches } from "../shared/schemas";

/** The types whose field fits on one line */
const ONE_LINE_TYPES = ["number", "integer", "string", "boolean"];

/**
 * The variants to offer for a value. `offerNone` says that None is a choice of its own, because
 * removing the value gives a different default.
 */
export function offeredVariants(schema: Schema, value: unknown, offerNone: boolean): Schema[] {
  const allVariants = schema.anyOf ?? [];

  // None is usually the default, which you get by removing the value. List it only when it means
  // something else, or when it's the current value.
  const listsNone = allVariants.some(isNullType) && (value === null || offerNone);
  // A tensor in a spec is a constant, so a number does the same job. Leave the tensor out when a
  // number is allowed, unless the value is already a tensor.
  const hidesTensor = allVariants.some(isNumeric) && tagOf(value) !== "$tensor";
  return allVariants.filter((variant) => {
    if (variant.type === "null") return listsNone;
    return !(variant["x-tensor"] && hidesTensor);
  });
}

/** Which variant a value is, or the first if it fits none. */
export function variantIndexOf(variants: Schema[], value: unknown): number {
  // A variant with no type fits any value, so try the others first
  const typedIndex = variants.findIndex((variant) => Object.keys(variant).length > 0 && matches(variant, value));
  if (typedIndex !== -1) return typedIndex;
  const anyIndex = variants.findIndex((variant) => matches(variant, value));
  return Math.max(0, anyIndex);
}

/** Whether a schema's field fits on one line. */
export function isOneLine(schema: Schema): boolean {
  if (schema.type === "null") return false;
  // The name of a method is too long to share its line with the menu
  const takesMethod = schema["x-ref"]?.some((kind) => kind === "method" || kind === "condition");
  if (takesMethod) return false;
  if (schema.enum || schema["x-ref"] || schema["x-tensor"]) return true;
  return schema.type !== undefined && ONE_LINE_TYPES.includes(schema.type);
}
