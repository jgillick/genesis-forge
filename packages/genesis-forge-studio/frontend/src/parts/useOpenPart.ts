import { useRef } from "react";
import type { Selection } from "../builder/selection";
import type { Registry, SpecData } from "../shared/api";
import type { PartId } from "./parts";
import { partOf } from "./specRows";
import type { SpecRow } from "./specRows";

/** The part that's open, from what's selected. Null while the panel is closed. */
export function useOpenPart(
  page: Selection,
  rows: SpecRow[],
  spec: SpecData | null,
  registry: Registry | null,
): PartId | null {
  const lastPart = useRef<PartId | null>(null);
  const found = spec && partOf(page, rows, spec, registry);
  if (found) lastPart.current = found;
  // Undo can take away the manager that's open, so stay in the part it was in
  return page && (found ?? lastPart.current);
}
