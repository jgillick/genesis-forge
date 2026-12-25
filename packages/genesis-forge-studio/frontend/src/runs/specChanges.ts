// How the spec a run trained differs from the one saved now
import type { SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";

export interface SpecChange {
  /** Where the value is, like "managers.rewards.args.cfg.height.weight" */
  path: string;
  before: unknown;
  after: unknown;
}

/** A spec with its managers in a dict by id, rather than in a list. */
const withManagersById = (spec: SpecData) => ({
  ...spec,
  managers: Object.fromEntries(spec.managers.map((manager) => [manager.id, manager])),
});

/**
 * The values that differ between two specs. Managers are compared by id rather than by position,
 * so adding one doesn't make every manager after it a change.
 */
export function specChanges(before: SpecData, after: SpecData): SpecChange[] {
  const found: SpecChange[] = [];
  const compare = (old: unknown, updated: unknown, path: string) => {
    const areObjects = isPlainObject(old) && isPlainObject(updated);
    if (areObjects) {
      const keys = new Set([...Object.keys(old), ...Object.keys(updated)]);
      for (const key of keys) {
        const keyPath = path ? `${path}.${key}` : key;
        compare(old[key], updated[key], keyPath);
      }
      return;
    }
    const isSame = JSON.stringify(old) === JSON.stringify(updated);
    if (!isSame) found.push({ path, before: old, after: updated });
  };
  compare(withManagersById(before), withManagersById(after), "");
  return found;
}
