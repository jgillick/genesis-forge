// What a schema accepts, and the values it starts with
import type { Registry, Schema } from "./api";
import { isPlainObject, tagOf } from "./json";
import { RefTarget, fitsRef } from "./refs";

// The categories of function that can subclass MdpFn itself
const PLAIN_FUNCTION_CATEGORIES = ["reward", "observation", "termination", "condition"];

/** Whether a schema is a dict from training iterations to values, like a curriculum's schedule. */
export const isIterationDict = (schema: Schema) => schema.propertyNames !== undefined;

/** Whether an MDP function of category `category` can go in a field that asks for category `wanted`. */
export function fitsCategory(category: string, wanted: string): boolean {
  if (wanted === "any") return true;
  // An interval event can be instant or last a while. Startup and reset events are always instant.
  if (wanted === "event") return category === "event" || category === "duration_event";
  if (wanted === "startup" || wanted === "reset") return category === "event";
  // Your own rewards, observations, terminations and conditions can all subclass MdpFn, so the server can't tell
  // which is which. Offer them for all of these. Events and curriculum functions have base classes
  // of their own.
  if (category === "any") return PLAIN_FUNCTION_CATEGORIES.includes(wanted);
  return category === wanted;
}

/** Whether a schema describes a value. Used to find which variant of an anyOf a value is. */
export function matches(schema: Schema, value: unknown): boolean {
  const tag = tagOf(value);
  if (schema["x-ref"]) return tag === "$ref";
  if (schema["x-fn"]) return tag === "$fn" || tag === "$code";
  if (schema["x-obj"]) return tag === "$obj";
  if (schema["x-tensor"]) return tag === "$tensor";
  if (schema.anyOf) return schema.anyOf.some((variant) => matches(variant, value));
  if (schema.enum) return schema.enum.includes(value);
  switch (schema.type) {
    case "null":
      return value === null;
    case "number":
      return typeof value === "number";
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "string":
      return typeof value === "string";
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value) && (!schema.prefixItems || value.length === schema.prefixItems.length);
    case "object":
      return isPlainObject(value) && tag === null;
    default:
      return true;
  }
}

/** The value a field or a new list item starts with. */
export function defaultFor(schema: Schema, registry: Registry | null, targets: RefTarget[]): unknown {
  const allowedRefs = schema["x-ref"];
  if (allowedRefs) {
    const firstFit = targets.find((target) => fitsRef(target, allowedRefs));
    return { $ref: firstFit?.id ?? "" };
  }
  const wantedCategory = schema["x-fn"];
  if (wantedCategory) {
    const functions = Object.entries(registry?.functions ?? {});
    const firstFit = functions.find(([, info]) => fitsCategory(info.category, wantedCategory));
    return { $fn: firstFit?.[0] ?? "" };
  }
  if (schema["x-obj"]) return { $obj: schema["x-obj"], args: {} };
  if (schema["x-tensor"]) return { $tensor: [0], per_env: false };
  if (schema.anyOf) {
    // Skip a $ref that the spec has nothing for, like a condition without a command manager
    const canStart = (option: Schema) => {
      const allowed = option["x-ref"];
      return option.type !== "null" && (!allowed || targets.some((target) => fitsRef(target, allowed)));
    };
    const variant = schema.anyOf.find(canStart) ?? schema.anyOf[0];
    return defaultFor(variant, registry, targets);
  }
  if (schema.enum) return schema.enum[0];
  switch (schema.type) {
    case "number":
    case "integer":
      return 0;
    case "string":
      return "";
    case "boolean":
      return false;
    case "null":
      return null;
    case "array":
      return (schema.prefixItems ?? []).map((item) => defaultFor(item, registry, targets) ?? 0);
    case "object": {
      const value: Record<string, unknown> = {};
      const { additionalProperties } = schema;
      const startsWithIteration = isIterationDict(schema) && typeof additionalProperties === "object";
      if (startsWithIteration) value["0"] = defaultFor(additionalProperties, registry, targets);
      for (const name of schema.required ?? []) {
        value[name] = defaultFor(schema.properties?.[name] ?? {}, registry, targets);
      }
      return value;
    }
    default:
      return 0;
  }
}

/** A short name for one variant of an anyOf, for the menu that picks between them. */
export function variantLabel(schema: Schema): string {
  const takesMethod = schema["x-ref"]?.includes("method");
  if (takesMethod) return "from a function";
  const takesCondition = schema["x-ref"]?.includes("condition");
  if (takesCondition) return "from a manager";
  if (schema["x-ref"]) return "reference";
  if (schema["x-fn"]) return "function";
  // A NoisyValue is a number with random noise added on each reset
  if (schema["x-obj"] === "NoisyValue") return "with noise";
  if (schema["x-obj"]) return schema["x-obj"];
  if (schema["x-tensor"]) return "tensor";
  if (schema.enum) return "choice";
  if (schema.anyOf) return "any of";
  switch (schema.type) {
    case "null":
      return "none";
    case "number":
      return "number";
    case "integer":
      return "integer";
    case "string":
      return "text";
    case "boolean":
      return "yes / no";
    case "array":
      return schema.prefixItems ? `${schema.prefixItems.length} values` : "list";
    case "object":
      // Without fixed keys, a dict's keys are joint, link or item names, or patterns that match them
      return schema.title ?? (schema.properties ? "settings" : "per name");
    default:
      return "value";
  }
}

/** The schema of a list of `length` numbers, like a position or a quaternion. */
export const vector = (length: number): Schema => ({
  type: "array",
  prefixItems: Array(length).fill({ type: "number" }),
});

export const isNumeric = (schema: Schema) => schema.type === "number" || schema.type === "integer";
export const isNullType = (schema: Schema) => schema.type === "null";
export const isStringList = (schema: Schema) => schema.type === "array" && schema.items?.type === "string";
