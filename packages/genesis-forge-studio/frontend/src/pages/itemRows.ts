// Which rows and columns the table of a manager's items has
import { FUNCTION_KINDS } from "../code/templates";
import type { Schema } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { withArticle } from "../shared/words";
import { itemNoun } from "./items";

// Only this many settings get a column, so the table stays readable. The inspector shows them all.
const MAX_SETTING_COLUMNS = 3;
// Item keys that don't get a settings column. The table shows most of these in another way.
const NOT_SETTING_COLUMNS = new Set([
  "fn",
  "params",
  "weight",
  "time_out",
  "description",
  "units",
  "interval_range_s",
  "duration_range_s",
]);

/** The kind of function an item holds, a key of FUNCTION_KINDS, or "any". */
export const itemCategory = (item: Schema): string => item.properties?.fn?.["x-fn"] ?? "any";

/** The word for one item, like "reward". */
export const itemWord = (item: Schema): string =>
  FUNCTION_KINDS[itemCategory(item)]?.noun ?? itemNoun(item.title ?? "item");

/** Whether the items are events that run on a timer. */
export const isTimed = (item: Schema): boolean => Boolean(item.properties?.interval_range_s);

/** The columns that not every table has. */
export interface ItemColumns {
  /** The settings that get a column each */
  settings: string[];
  weight: boolean;
  /** When a timed event happens, with its two time ranges in words */
  timing: boolean;
}

export function itemColumns(item: Schema, items: Record<string, unknown>): ItemColumns {
  // A setting gets a column if any item sets it, like an observation's noise
  const isSetByAnItem = (setting: string) =>
    Object.values(items).some((value) => isPlainObject(value) && setting in value);
  const settings = Object.keys(item.properties ?? {})
    .filter((setting) => !NOT_SETTING_COLUMNS.has(setting) && isSetByAnItem(setting))
    .slice(0, MAX_SETTING_COLUMNS);
  return { settings, weight: Boolean(item.properties?.weight), timing: isTimed(item) };
}

/** Rows that go together in the table, with their own button to add to them. */
export interface RowGroup {
  /** Null when the table has only one group, which needs no heading */
  title: string | null;
  /** What the button adds, like "a termination" */
  adds: string;
  names: string[];
  /** The keys a new item in this group starts with */
  extra: Record<string, unknown>;
}

/**
 * The rows of the table. A termination's time_out flag says whether it ends the episode as a
 * timeout or a failure, so those are separate groups.
 */
export function rowGroups(item: Schema, items: Record<string, unknown>): RowGroup[] {
  const names = Object.keys(items);
  if (!item.properties?.time_out) return [{ title: null, adds: withArticle(itemWord(item)), names, extra: {} }];
  const isTimeout = (name: string) => isPlainObject(items[name]) && items[name].time_out === true;
  const failures = names.filter((name) => !isTimeout(name));
  const timeouts = names.filter(isTimeout);
  return [
    { title: "Failures", adds: "a termination", names: failures, extra: {} },
    { title: "Timeouts", adds: "a timeout", names: timeouts, extra: { time_out: true } },
  ];
}
