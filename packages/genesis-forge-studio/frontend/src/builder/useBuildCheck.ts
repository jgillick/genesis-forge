import { useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { CheckResult, SpecData } from "../shared/api";
import { useLastBuild } from "./useLastBuild";

interface BuildCheckOptions {
  experimentId: string;
  spec: SpecData | null;
  dirty: boolean;
  save: () => Promise<boolean>;
}

/** Builds the environment once, to find problems that only show then. */
export function useBuildCheck({ experimentId, spec, dirty, save }: BuildCheckOptions) {
  const { built, remember } = useLastBuild(experimentId);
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
      const newResult = await api.checkSpec(experimentId);
      setResult(newResult);
      if (newResult.ok && spec) remember({ result: newResult, spec });
    } catch (error) {
      setResult({ ok: false, error: errorMessage(error) });
    }
    setRunning(false);
  };
  const dismiss = () => setResult(null);

  return { running, result, lastBuild: built, run, dismiss };
}

export type BuildCheck = ReturnType<typeof useBuildCheck>;
