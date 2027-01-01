import { filterKeys, renameKey } from "../shared/json";

/** Functions that rename, change and remove the items of a dict. The items keep their order. */
export function itemEdits(items: Record<string, unknown>, onChange: (value: unknown) => void) {
  return {
    /** Returns null, or the reason the name is refused */
    rename: (from: string, to: string) => {
      const isTaken = Object.keys(items).includes(to);
      if (!to || isTaken) return `'${to}' is already here.`;
      onChange(renameKey(items, from, to));
      return null;
    },
    setItem: (key: string, value: unknown) => onChange({ ...items, [key]: value }),
    remove: (key: string) => onChange(filterKeys(items, (other) => other !== key)),
  };
}
