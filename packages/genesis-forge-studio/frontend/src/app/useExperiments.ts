import { useCallback, useEffect, useState } from "react";
import type { Dispatch, SetStateAction } from "react";
import { api, errorMessage } from "../shared/api";
import type { Example, Experiment, WorkspaceInfo } from "../shared/api";
import { lastExperiment } from "./lastExperiment";

/**
 * The workspace's experiments, and the examples a new spec can start from. When they load,
 * `setOpenId` gets another experiment to open if the open one doesn't exist.
 */
export function useExperiments(
  workspaceInfo: WorkspaceInfo | null,
  setOpenId: Dispatch<SetStateAction<string | undefined>>,
  onError: (message: string) => void,
) {
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [loaded, setLoaded] = useState(false);

  const workspace = workspaceInfo?.workspace;

  const loadExperiments = useCallback(async () => {
    try {
      const listing = await api.experiments();
      setExperiments(listing.experiments);
      setExamples(listing.examples);
      setLoaded(true);
      // Keep the open experiment if it still exists. Otherwise open the one that was open last,
      // or else the first spec. A workspace with only code can open nothing, which shows the form
      // for a first spec.
      const lastId = workspace ? lastExperiment(workspace) : null;
      const last = listing.experiments.find(({ id }) => id === lastId);
      const firstSpec = listing.experiments.find(({ kind }) => kind === "spec");
      setOpenId((current) => {
        const stillExists = listing.experiments.some(({ id }) => id === current);
        return stillExists ? current : (last ?? firstSpec)?.id;
      });
    } catch (error) {
      onError(errorMessage(error));
    }
  }, [workspace, setOpenId, onError]);

  // This depends on workspaceInfo and not only its path, so that opening the same workspace
  // again reloads its experiments
  useEffect(() => {
    if (workspaceInfo?.workspace) loadExperiments();
  }, [workspaceInfo, loadExperiments]);

  const clearExperiments = useCallback(() => {
    setLoaded(false);
    setExperiments([]);
  }, []);

  return { experiments, examples, loaded, loadExperiments, clearExperiments };
}
