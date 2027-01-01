import { useCallback, useEffect, useState } from "react";
import { api, CLOSE_TIMEOUT_MS, errorMessage } from "../shared/api";
import { closeWindow, useNativeClose, useNativeReload } from "./nativeWindow";
import { usePageCheckIn } from "./usePageCheckIn";
import { useUnloadWarning } from "./useUnloadWarning";
import type { UnsavedEdits } from "./useUnsavedEdits";

/** Closes the page, which can quit the studio, and asks first when that would stop a run. */
export function useLifetime(
  { hasEdits, setHasEdits, confirmLeave }: UnsavedEdits,
  shownRuns: string | null,
  onError: (message: string) => void,
) {
  const [stopped, setStopped] = useState(false);
  // Whether the dialog that asks about stopping the run is open
  const [asking, setAsking] = useState(false);
  const { status, isAnswering, closingStopsTraining, checkIn, leave } = usePageCheckIn(hasEdits, shownRuns, stopped);

  // The browser's own question can't mention training, so ask again in a dialog
  const ask = useCallback(() => setAsking(true), []);
  const stopAsking = useCallback(() => setAsking(false), []);
  useUnloadWarning(closingStopsTraining && !stopped, ask);

  const askToClose = useCallback(async () => {
    if (!stopped) {
      // A run may have started since the last check-in
      const latest = await checkIn(AbortSignal.timeout(CLOSE_TIMEOUT_MS));
      const stopsTraining = latest?.closing_stops_training ?? closingStopsTraining;
      if (stopsTraining) {
        ask();
        return;
      }
    }
    const mayLeave = confirmLeave();
    if (!mayLeave) return;
    await leave();
    closeWindow();
  }, [closingStopsTraining, stopped, ask, checkIn, confirmLeave, leave]);
  useNativeClose(askToClose);
  useNativeReload(confirmLeave);

  // By the time this runs, React has removed the warnings about closing the page. It closes an app
  // window. The browser ignores it in a tab, which then shows StoppedPage.
  useEffect(() => {
    if (stopped) closeWindow();
  }, [stopped]);

  /** Quit the studio, even if that stops a run. */
  const quit = async () => {
    setAsking(false);
    const { others_have_edits } = (await checkIn()) ?? status;
    const mayLeave = confirmLeave();
    if (!mayLeave) return;
    const mayLoseOthers =
      !others_have_edits || confirm("Another window of the studio has unsaved changes. Quit and lose them?");
    if (!mayLoseOthers) return;
    try {
      await api.quit();
    } catch (error) {
      onError(errorMessage(error));
      return;
    }
    setHasEdits(false);
    setStopped(true);
  };

  const setAlerts = async (on: boolean) => {
    try {
      await api.setAlerts(on);
      await checkIn();
    } catch (error) {
      onError(errorMessage(error));
    }
  };

  return {
    isAnswering,
    closingStopsTraining,
    asking,
    stopped,
    stopAsking,
    quit,
    alerts: status.alerts,
    setAlerts,
  };
}
