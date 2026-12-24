import { useCallback, useEffect, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Run } from "../shared/api";
import { REFRESH_MS } from "./refresh";

/** The open experiment's runs, the newest first. */
export function useRuns(
  experimentId: string | undefined,
  workspace: string | null | undefined,
  onError: (message: string) => void,
) {
  const [runs, setRuns] = useState<Run[]>([]);

  useEffect(() => {
    setRuns([]);
    if (!experimentId || !workspace) return;
    // A reply that comes after another experiment is picked must be ignored, or it would
    // replace that experiment's runs
    let current = true;
    const loadRuns = async () => {
      try {
        const loadedRuns = await api.runs(experimentId);
        if (current) setRuns(loadedRuns);
      } catch (error) {
        if (current) onError(errorMessage(error));
      }
    };
    loadRuns();
    const timer = setInterval(loadRuns, REFRESH_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [experimentId, workspace, onError]);

  const addRun = (run: Run) => setRuns((current) => [run, ...current]);
  const updateRun = useCallback((run: Run) => {
    setRuns((current) => current.map((other) => (other.id === run.id ? run : other)));
  }, []);
  const clearRuns = useCallback(() => setRuns([]), []);

  // Just after another experiment is picked, the list still holds the last one's runs
  const experimentRuns = runs.filter((run) => run.experiment_id === experimentId);
  return { runs: experimentRuns, addRun, updateRun, clearRuns };
}
