// What's wrong with the spec
import { useEffect, useState } from "react";
import { api } from "../shared/api";
import type { SpecData, SpecProblem } from "../shared/api";

// How long to wait after an edit before checking the spec again
const VALIDATE_DELAY_MS = 400;

/**
 * What's wrong with the spec, checked again a moment after each edit. The setter is for a save,
 * which gets the problems back from the server too.
 */
export function useProblems(experimentId: string, spec: SpecData | null, codeAllowed: boolean) {
  const [problems, setProblems] = useState<SpecProblem[]>([]);
  useEffect(() => {
    if (!spec) return;
    // A slow reply for an older version of the spec must be ignored. Otherwise it could arrive
    // last and show problems that are already fixed.
    let current = true;
    const timer = setTimeout(() => {
      api.validateSpec(experimentId, spec).then(
        (reply) => current && setProblems(reply.errors),
        () => {}, // Keep the last problems. The next edit checks again.
      );
    }, VALIDATE_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [experimentId, spec, codeAllowed]);
  return [problems, setProblems] as const;
}
