import { useState } from "react";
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

  const run = async () => {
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
  };
  const dismiss = () => setResult(null);

  return { running, result, run, dismiss };
}

export type BuildCheck = ReturnType<typeof useBuildCheck>;
