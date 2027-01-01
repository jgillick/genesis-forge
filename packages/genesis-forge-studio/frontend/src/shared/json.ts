// Plain JSON values, and the tagged ones a spec uses, like {"$ref": "actuators"}

type Tag = "$ref" | "$fn" | "$obj" | "$tensor" | "$code";

const TAGS: Tag[] = ["$ref", "$fn", "$obj", "$tensor", "$code"];

export const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** The tag of a tagged value, like {"$ref": "actuators"}, or null for plain JSON. */
export function tagOf(value: unknown): Tag | null {
  const isObject = isPlainObject(value);
  if (!isObject) return null;
  return TAGS.find((tag) => tag in value) ?? null;
}

/** What a `$ref` points to, like "actuators", or null for any other value. */
export function refTarget(value: unknown): string | null {
  const isRef = isPlainObject(value) && typeof value.$ref === "string";
  return isRef ? String(value.$ref) : null;
}

/** A copy of a dict with only the keys that `keep` accepts. */
export const filterKeys = <T>(dict: Record<string, T>, keep: (key: string) => boolean): Record<string, T> =>
  Object.fromEntries(Object.entries(dict).filter(([key]) => keep(key)));

/** A copy of a dict with each value replaced by what `change` returns for it. */
export const mapValues = <T, Result>(
  dict: Record<string, T>,
  change: (value: T, key: string) => Result,
): Record<string, Result> => Object.fromEntries(Object.entries(dict).map(([key, value]) => [key, change(value, key)]));

/** A copy of a dict with one key renamed, in the same order. */
export function renameKey<T>(dict: Record<string, T>, from: string, to: string): Record<string, T> {
  const renamed = Object.entries(dict).map(([key, value]) => [key === from ? to : key, value]);
  return Object.fromEntries(renamed);
}

/** Move a key of a dict in front of another one, or to the end. This changes the dict itself. */
export function moveKey(dict: Record<string, unknown>, name: string, before: string | null) {
  const names = Object.keys(dict).filter((key) => key !== name);
  const index = before === null ? -1 : names.indexOf(before);
  names.splice(index === -1 ? names.length : index, 0, name);
  // A dict keeps its keys in the order they were added
  for (const key of names) {
    const value = dict[key];
    delete dict[key];
    dict[key] = value;
  }
}

/** Items grouped by a key. Groups and their items keep the order they first appear in. */
export function groupBy<T>(items: T[], keyOf: (item: T) => string): [string, T[]][] {
  const groups = new Map<string, T[]>();
  for (const item of items) {
    const key = keyOf(item);
    groups.set(key, [...(groups.get(key) ?? []), item]);
  }
  return [...groups.entries()];
}
