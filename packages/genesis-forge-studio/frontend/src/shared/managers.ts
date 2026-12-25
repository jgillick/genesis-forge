// Reading a spec's managers
import type { ManagerData, Registry, SpecProblem } from "./api";
import { isPlainObject } from "./json";

/** The problems found at exactly this path. */
export const problemsAt = (problems: SpecProblem[], path: string) =>
  problems.filter((problem) => problem.where === path);

/** A manager's type, like "reward". It's "unknown" until the catalog loads, or if the class isn't in it. */
export const managerType = (registry: Registry | null, manager: ManagerData) =>
  registry?.managers[manager.class]?.type ?? "unknown";

/** The path of a manager in the server's problems, as its validate() writes it. */
export const managerPath = (index: number, id: string) => `managers[${index}] (${id})`;

/**
 * The name of the manager argument that holds an item, like "cfg" for a reward. The argument is
 * a dict of items that each hold a function.
 */
export function itemParam(manager: ManagerData, key: string): string | undefined {
  return Object.keys(manager.args).find((param) => {
    const items = manager.args[param];
    return isPlainObject(items) && isPlainObject(items[key]) && "fn" in items[key];
  });
}

/** An item of a manager that holds a function, like a reward. */
export interface ItemEntry {
  /** What a $ref calls the item's function, like "rewards.cfg.air_time" */
  ref: string;
  name: string;
  fn: Record<string, unknown>;
}

/** The items of a manager, from every argument that holds some. */
export const itemEntries = (manager: ManagerData): ItemEntry[] =>
  Object.entries(manager.args).flatMap(([param, items]) => {
    const isDict = isPlainObject(items);
    if (!isDict) return [];
    return Object.entries(items).flatMap(([name, item]) => {
      const fn = isPlainObject(item) ? item.fn : undefined;
      return isPlainObject(fn) ? [{ ref: `${manager.id}.${param}.${name}`, name, fn }] : [];
    });
  });
