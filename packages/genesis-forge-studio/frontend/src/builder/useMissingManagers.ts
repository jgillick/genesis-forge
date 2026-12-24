import { useEffect } from "react";
import type { Registry, SpecData } from "../shared/api";
import { managerType } from "../shared/managers";
import { NEEDED_TO_TRAIN } from "./purposes";

/** Reports the managers that are missing and needed to train, worded as in NEEDED_TO_TRAIN. */
export function useMissingManagers(
  spec: SpecData | null,
  registry: Registry | null,
  onMissingChange: (missing: string[]) => void,
) {
  const usedTypes = new Set(spec?.managers.map((manager) => managerType(registry, manager)));
  // Before the spec and the catalog are read, no manager can be called missing
  const canTellMissing = spec !== null && registry !== null;
  const missingManagers = Object.entries(NEEDED_TO_TRAIN)
    .filter(([type]) => canTellMissing && !usedTypes.has(type))
    .map(([, description]) => description);
  // Join the list into one string, so the parent is only told when the missing managers change
  const missingText = missingManagers.join("\n");
  useEffect(() => onMissingChange(missingText ? missingText.split("\n") : []), [missingText, onMissingChange]);
}
