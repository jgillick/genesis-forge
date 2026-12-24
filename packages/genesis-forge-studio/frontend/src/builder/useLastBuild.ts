// Remembers the last build check that worked
import { useCallback, useState } from "react";
import type { CheckResult, SpecData } from "../shared/api";

/** The result of a build that worked, and the spec that was built. */
export interface LastBuild {
  result: CheckResult;
  spec: SpecData;
}

/**
 * The last build that worked. It gives the observation table its sizes, and shows which items
 * have changed since the build. It's kept in the tab's session storage, so a reload doesn't lose
 * a build that took a while.
 */
export function useLastBuild(experimentId: string) {
  const key = `gf-studio:built:${experimentId}`;
  // Read storage once. The app makes a new builder for each experiment.
  const [built, setBuilt] = useState<LastBuild | null>(() => {
    try {
      return JSON.parse(sessionStorage.getItem(key) ?? "null");
    } catch {
      return null;
    }
  });
  const remember = useCallback(
    (build: LastBuild) => {
      setBuilt(build);
      sessionStorage.setItem(key, JSON.stringify(build));
    },
    [key],
  );
  return { built, remember };
}
