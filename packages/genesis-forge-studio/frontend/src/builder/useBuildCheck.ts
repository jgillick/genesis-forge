import { useCallback, useMemo, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { CheckResult } from "../shared/api";

interface BuildCheckOptions {
  experimentId: string;
  dirty: boolean;
  save: () => Promise<boolean>;
}

/** Builds the environment once, to find problems that only show then. */
export function useBuildCheck({ experimentId, dirty, save }: BuildCheckOptions) {
  const [running, setRunning] = useState(false);
  // The result of the last check, until it's dismissed
  const [result, setResult] = useState<CheckResult | null>(null);

  const run = useCallback(async () => {
    // The server builds the saved spec
    if (dirty) {
      const didSave = await save();
      if (!didSave) return;
    }
    setRunning(true);
    setResult(null);
    try {
      setResult(await api.checkSpec(experimentId));
    } catch (error) {
      setResult({ ok: false, error: errorMessage(error) });
    }
    setRunning(false);
  }, [experimentId, dirty, save]);
  const dismiss = useCallback(() => setResult(null), []);

  return useMemo(() => ({ running, result, run, dismiss }), [running, result, run, dismiss]);
}

export type BuildCheck = ReturnType<typeof useBuildCheck>;
