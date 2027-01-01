// Reading and making a manager's items, like a reward manager's rewards. A manager keeps them in
// a dict by name, and each item holds a function.
import type { ManagerData, Registry, Schema } from "../shared/api";
import { FUNCTION_KINDS } from "../code/templates";
import { isPlainObject } from "../shared/json";
import { RefTarget } from "../shared/refs";
import { defaultFor } from "../shared/schemas";
import { uniqueName } from "../shared/names";

/** Whether a schema is a dict of items that each hold a function, like rewards or observations. */
const isItemDict = (schema: Schema) =>
  schema.type === "object" &&
  typeof schema.additionalProperties === "object" &&
  Boolean(schema.additionalProperties.properties?.fn?.["x-fn"]);

/**
 * The schema of one item in an argument that holds items, or null if the argument holds
 * something else. The argument may also allow None, like an event manager's on_reset.
 */
function itemSchema(schema: Schema): Schema | null {
  const variants = [schema, ...(schema.anyOf ?? [])];
  const items = variants.find(isItemDict)?.additionalProperties;
  return typeof items === "object" ? items : null;
}

/** An argument of a manager that holds items, like a reward manager's cfg. */
export interface ItemGroup {
  param: string;
  /** The schema of one item */
  item: Schema;
}

/**
 * The arguments of a manager that hold its items. Most managers have one, like a reward manager's
 * cfg. An event manager has one for each time its events run. A deprecated argument, like the
 * event manager's cfg, is only included if the spec sets it.
 */
export function itemGroupsOf(manager: ManagerData | undefined, registry: Registry | null): ItemGroup[] {
  const params = manager && registry?.managers[manager.class]?.params;
  return Object.entries(params ?? {}).flatMap(([param, info]) => {
    const item = itemSchema(info.schema);
    const isSet = param in (manager?.args ?? {});
    if (!item || (info.deprecated && !isSet)) return [];
    return [{ param, item }];
  });
}

/** The items in one of a manager's arguments, by name. */
export function itemsIn(manager: ManagerData, param: string): Record<string, unknown> {
  const items = manager.args[param];
  return isPlainObject(items) ? items : {};
}

/**
 * The names of all of a manager's items. A new item needs a name that none of them has, because an
 * event manager refuses the same name in two of its arguments.
 */
export const getItemNames = (manager: ManagerData, registry: Registry | null): string[] =>
  itemGroupsOf(manager, registry).flatMap(({ param }) => Object.keys(itemsIn(manager, param)));

/** The group that has the item with this name. */
export function itemGroupOf(
  manager: ManagerData | undefined,
  registry: Registry | null,
  key: string,
): ItemGroup | undefined {
  return itemGroupsOf(manager, registry).find(({ param }) => {
    const items = manager?.args[param];
    return isPlainObject(items) && key in items;
  });
}

const functionName = (path: string) => path.slice(path.lastIndexOf(".") + 1);

/**
 * Makes an item that holds a function, and returns its name and value. The name comes from the
 * function. The value has the keys the item's schema requires, and any extra ones, like time_out
 * for a timeout.
 */
export function newItem(
  taken: string[],
  item: Schema,
  fn: string,
  extra: Record<string, unknown>,
  registry: Registry | null,
  targets: RefTarget[],
): [string, Record<string, unknown>] {
  const key = uniqueName(functionName(fn), taken);
  const blank = defaultFor(item, registry, targets);
  const required = isPlainObject(blank) ? blank : {};
  const added: Record<string, unknown> = { ...required, fn: { $fn: fn }, ...extra };
  // A weight of 0 would make the new reward do nothing
  if (added.weight === 0) added.weight = 1;
  return [key, added];
}

const SUMMARY_TYPES = ["number", "string", "boolean"];
const SUMMARY_DIGITS = 4;

/** Text for a plain argument, with a number rounded to a few digits. */
const argumentText = (value: unknown) =>
  String(typeof value === "number" ? Number(value.toPrecision(SUMMARY_DIGITS)) : value);

/**
 * The function an item holds: its name without the module, and a line with its
 * number, text and yes/no arguments, like "target_height 0.3 · sigma 0.25".
 */
export function itemFunction(value: unknown): { short: string; summary: string } {
  const item = isPlainObject(value) ? value : {};
  const call = isPlainObject(item.fn) ? item.fn : {};
  const fn = String(call.$fn ?? call.$code ?? "");
  const args = isPlainObject(call.args) ? call.args : {};
  const plainArgs = Object.entries(args).filter(([, arg]) => SUMMARY_TYPES.includes(typeof arg));
  const parts = plainArgs.map(([name, arg]) => `${name} ${argumentText(arg)}`);
  // When a curriculum changes a value, like "iterations 0, 200"
  const { iterations } = args;
  const hasIterations = isPlainObject(iterations);
  if (hasIterations) parts.push(`iterations ${Object.keys(iterations).join(", ")}`);
  const summary = parts.join(" · ");
  return { short: functionName(fn), summary };
}

/** The word for an item, from the name of its class, like "reward" for "RewardConfig". */
export const itemNoun = (title: string) =>
  title
    .replace(/Config$/, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .toLowerCase();

/** The kind of function an item holds, a key of FUNCTION_KINDS, or "any". */
export const itemCategory = (item: Schema): string => item.properties?.fn?.["x-fn"] ?? "any";

/** The word for one item, like "reward". */
export const itemWord = (item: Schema): string =>
  FUNCTION_KINDS[itemCategory(item)]?.noun ?? itemNoun(item.title ?? "item");
