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
