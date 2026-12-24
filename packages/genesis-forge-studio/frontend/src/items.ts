// A manager's items: a dict of named items that each hold a function, like a reward
// manager's rewards. These read and make them; the forms and tables show them.
import type { ManagerData, Registry, Schema } from "./api";
import { defaultFor, isPlainObject, RefTarget } from "./spec";

/** Whether a schema is a dict of items that each hold a function, like rewards or observations. */
const isFnMap = (schema: Schema) =>
  schema.type === "object" &&
  typeof schema.additionalProperties === "object" &&
  Boolean(schema.additionalProperties.properties?.fn?.["x-fn"]);

/**
 * The schema of one item, where a param is a dict of items that each hold a function, like a
 * reward manager's cfg or an event manager's on_reset, which may also be None.
 */
function fnMapItem(schema: Schema): Schema | null {
  const map = [schema, ...(schema.anyOf ?? [])].find(isFnMap);
  return map && typeof map.additionalProperties === "object" ? map.additionalProperties : null;
}

/** An argument of a manager that holds items, like a reward manager's cfg, and one item's schema. */
export interface ItemGroup {
  param: string;
  item: Schema;
}

/**
 * The arguments of a manager that hold its items. Most have one, like a reward manager's cfg;
 * an event manager has one for each time its events run. A deprecated one, like the event
 * manager's old cfg, is only there while it holds something.
 */
export function itemGroupsOf(manager: ManagerData | undefined, registry: Registry | null): ItemGroup[] {
  const params = manager && registry?.managers[manager.class]?.params;
  return Object.entries(params ?? {}).flatMap(([param, info]) => {
    const item = fnMapItem(info.schema);
    if (!item || (info.deprecated && !(param in (manager?.args ?? {})))) return [];
    return [{ param, item }];
  });
}

/** The group an item of a manager is in, by the item's name. */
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

// What each of an event manager's groups is called on its page
const GROUP_TITLES: Record<string, string> = {
  on_startup: "At startup",
  on_reset: "On reset",
  on_interval: "During an episode",
  cfg: "During an episode",
};

/** What a group of items is called where a manager has more than one, like "On reset". */
export const groupTitle = (param: string) => GROUP_TITLES[param] ?? param;

/**
 * A new item holding this function, named after it, with what the item's schema needs and any
 * extra keys, like time_out for a timeout.
 */
export function newItem(
  taken: string[],
  item: Schema,
  fn: string,
  extra: Record<string, unknown>,
  registry: Registry | null,
  targets: RefTarget[],
): [string, Record<string, unknown>] {
  const base = fn.slice(fn.lastIndexOf(".") + 1);
  let key = base;
  for (let n = 2; taken.includes(key); n++) key = `${base}_${n}`;
  const blank = defaultFor(item, registry, targets);
  const added: Record<string, unknown> = { ...(isPlainObject(blank) ? blank : {}), fn: { $fn: fn }, ...extra };
  // A weight of 0 would make the new reward do nothing
  if (added.weight === 0) added.weight = 1;
  return [key, added];
}

/** The function an item holds, its name without its module, and its plain arguments in a line. */
export function itemFunction(value: unknown): { fn: string; short: string; summary: string } {
  const term = isPlainObject(value) ? value : {};
  const fn = isPlainObject(term.fn) ? String(term.fn.$fn ?? term.fn.$code ?? "") : "";
  const args = isPlainObject(term.fn) && isPlainObject(term.fn.args) ? term.fn.args : {};
  const summary = Object.entries(args)
    .filter(([, v]) => ["number", "string", "boolean"].includes(typeof v))
    .map(([k, v]) => `${k} ${typeof v === "number" ? Number(v.toPrecision(4)) : String(v)}`)
    .join(" · ");
  return { fn, short: fn.slice(fn.lastIndexOf(".") + 1), summary };
}

/** "RewardConfig" as "reward", for saying what an item is. */
export const itemNoun = (title: string) =>
  title
    .replace(/Config$/, "")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .toLowerCase();
