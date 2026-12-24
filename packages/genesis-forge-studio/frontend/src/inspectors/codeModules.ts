// What your own modules hold, as the catalog has it
import { FUNCTION_KINDS } from "../code/templates";
import type { Registry } from "../shared/api";

/** The functions the catalog found in a module, by their full names. */
const functionsIn = (module: string, registry: Registry | null) =>
  Object.entries(registry?.functions ?? {}).filter(([name]) => name.startsWith(`${module}.`));

/** The kind of function a module holds, which picks the help the code editor opens with. */
export function kindOf(module: string, registry: Registry | null): string {
  const [firstFunction] = functionsIn(module, registry);
  if (firstFunction) return firstFunction[1].category;
  const kindOfNewModule = Object.keys(FUNCTION_KINDS).find((kind) => FUNCTION_KINDS[kind].module === module);
  return kindOfNewModule ?? "reward";
}

/** A module's functions as text, like "upright (reward), wobble". */
export function functionsLabel(module: string, registry: Registry | null): string {
  const labels = functionsIn(module, registry).map(([fullName, info]) => {
    const name = fullName.slice(module.length + 1);
    return info.category === "any" ? name : `${name} (${info.category})`;
  });
  return labels.length ? labels.join(", ") : "No functions in it yet.";
}
