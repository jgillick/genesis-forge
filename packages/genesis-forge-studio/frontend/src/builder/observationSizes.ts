import type { ManagerData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import type { LastBuild } from "./useLastBuild";

/** Each observation's size in the last build, or null if the item is new or its function has changed. */
export function observationSizes(
  manager: ManagerData,
  param: string,
  built: LastBuild | null,
): Record<string, number | null> {
  const items = isPlainObject(manager.args[param]) ? manager.args[param] : {};
  const builtItems = built?.spec.managers.find((other) => other.id === manager.id)?.args[param];
  const builtSizes = built?.result.observation_items?.[manager.id] ?? {};
  // Only the function decides the size. The scale, noise and clip don't change it.
  const functionOf = (item: unknown) => (isPlainObject(item) ? JSON.stringify([item.fn, item.params]) : null);

  const sizes: Record<string, number | null> = {};
  for (const [key, item] of Object.entries(items)) {
    const isUnchanged = isPlainObject(builtItems) && functionOf(builtItems[key]) === functionOf(item);
    sizes[key] = isUnchanged && key in builtSizes ? builtSizes[key] : null;
  }
  return sizes;
}
