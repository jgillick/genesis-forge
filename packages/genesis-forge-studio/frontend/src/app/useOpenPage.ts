import { useCallback, useEffect, useState } from "react";
import { arrived, navigate, stay } from "./nav";
import { readHash } from "./pageHash";
import type { View } from "./pageHash";
import type { UnsavedEdits } from "./useUnsavedEdits";

/**
 * Which experiment, run and view are open. They start as the URL says, and follow it when the user
 * goes back or forward. Leaving an experiment with unsaved edits asks first.
 */
export function useOpenPage({ setHasEdits, confirmLeave }: UnsavedEdits) {
  const [experimentId, setExperimentId] = useState(() => readHash().experiment);
  // The run the user picked. Undefined shows the newest one.
  const [runId, setRunId] = useState(() => readHash().run);
  const [view, setView] = useState<View>(() => readHash().view ?? "build");

  const openExperiment = (id: string, nextView?: View) => {
    const isSameExperiment = id === experimentId;
    const mayLeave = isSameExperiment || confirmLeave();
    if (!mayLeave) return;
    if (!isSameExperiment) setHasEdits(false);
    navigate();
    setExperimentId(id);
    setRunId(undefined);
    if (nextView) setView(nextView);
  };

  const openView = (nextView: View) => {
    navigate();
    setView(nextView);
  };

  const openStartedRun = (id: string) => {
    navigate();
    setRunId(id);
    setView("runs");
  };

  /** Open nothing, as for a workspace that was just opened. */
  const clearPage = useCallback(() => {
    setExperimentId(undefined);
    setRunId(undefined);
    setView("build");
    navigate();
  }, []);

  // Back and Forward change the URL, so show what the new URL says
  useEffect(() => {
    const onPopState = () => {
      const next = readHash();
      const isSameExperiment = next.experiment === experimentId;
      const mayLeave = isSameExperiment || confirmLeave();
      if (!mayLeave) {
        stay();
        return;
      }
      if (!isSameExperiment) setHasEdits(false);
      arrived();
      setExperimentId(next.experiment);
      setRunId(next.run);
      setView(next.view ?? "build");
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, [experimentId, setHasEdits, confirmLeave]);

  return { experimentId, runId, view, setExperimentId, setRunId, openExperiment, openView, openStartedRun, clearPage };
}
