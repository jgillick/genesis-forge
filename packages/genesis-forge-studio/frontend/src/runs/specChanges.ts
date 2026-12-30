// How the spec a run trained differs from the one saved now
import type { SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { capitalize } from "../shared/words";

export interface SpecChange {
  /** The part of the spec it's in, like "Rewards" */
  group: string;
  /** Where the value is in that part, like "height › weight" */
  setting: string;
  before: unknown;
  after: unknown;
}

// The arguments that hold a manager's items. Every item is in one, so it's left out.
const ITEMS_ARGS = ["cfg", "term_cfg"];

// The arguments whose items an event manager runs in order
const ORDERED_EVENTS = ["on_startup", "on_reset"];

/** Keys as text. They can have dots of their own, like ".*_hip", so an arrowhead goes between them. */
const joinKeys = (keys: string[]) => keys.join(" › ");

/** A manager's id as a title, like "Reward manager" for "reward_manager". */
const managerTitle = (id: string) => capitalize(id.replace(/_/g, " "));

/** A value in a manager, by its keys after the manager's id. A whole manager goes by its class. */
function managerSetting(keys: string[], manager: unknown): string {
  const isWhole = keys.length === 0;
  if (isWhole) return isPlainObject(manager) ? String(manager.class) : "manager";
  const inArgs = keys[0] === "args" ? keys.slice(1) : keys;
  const isItem = ITEMS_ARGS.includes(inArgs[0]) && inArgs.length > 1;
  const shown = isItem ? inArgs.slice(1) : inArgs;
  return joinKeys(shown);
}

/** The part of the spec a value is in, and where it is in that part. */
function placeOf(keys: string[], value: unknown): Pick<SpecChange, "group" | "setting"> {
  const [area, name, ...rest] = keys;
  if (area === "managers") return { group: managerTitle(name), setting: managerSetting(rest, value) };
  const isRobotOrSensor = area === "scene" && ["robot", "sensors"].includes(name) && rest.length > 0;
  if (isRobotOrSensor) return { group: capitalize(name), setting: joinKeys(rest) };
  const hasOwnGroup = ["scene", "env", "training"].includes(area) && name !== undefined;
  if (!hasOwnGroup) return { group: "Experiment", setting: joinKeys(keys) };
  const setting = joinKeys([name, ...rest]);
  return { group: area === "env" ? "Environment" : capitalize(area), setting };
}

/** A spec with its managers in a dict by id, rather than in a list. */
const withManagersById = (spec: SpecData) => ({
  ...spec,
  managers: Object.fromEntries(spec.managers.map((manager) => [manager.id, manager])),
});

/**
 * Whether these keys lead to items whose order matters. The policy gets its observations in order,
 * and events can build on the ones before them. Every other order is only for reading.
 */
function isOrdered(keys: string[], spec: SpecData): boolean {
  const [area, id, args, param] = keys;
  const isArgument = area === "managers" && args === "args" && keys.length === 4;
  if (!isArgument) return false;
  const manager = spec.managers.find((candidate) => candidate.id === id);
  const isObservations = manager?.class === "ObservationManager" && param === "cfg";
  return isObservations || ORDERED_EVENTS.includes(param);
}

/** The names that two dicts both have, in the order the first one has them. */
const sharedNames = (dict: Record<string, unknown>, other: Record<string, unknown>) =>
  Object.keys(dict).filter((name) => name in other);

/**
 * The values that differ between two specs. Managers are compared by id rather than by position,
 * so adding one doesn't make every manager after it a change.
 */
export function specChanges(before: SpecData, after: SpecData): SpecChange[] {
  const found: SpecChange[] = [];
  const compare = (old: unknown, updated: unknown, keys: string[]) => {
    const areObjects = isPlainObject(old) && isPlainObject(updated);
    if (areObjects) {
      const allKeys = new Set([...Object.keys(old), ...Object.keys(updated)]);
      for (const key of allKeys) compare(old[key], updated[key], [...keys, key]);
      // An added or removed item is a change of its own, so only compare the order of the others
      const hasOrder = isOrdered(keys, after);
      if (hasOrder) compare(sharedNames(old, updated), sharedNames(updated, old), [...keys, "order"]);
      return;
    }
    const isSame = JSON.stringify(old) === JSON.stringify(updated);
    if (isSame) return;
    const place = placeOf(keys, updated ?? old);
    found.push({ ...place, before: old, after: updated });
  };
  compare(withManagersById(before), withManagersById(after), []);
  return found;
}
