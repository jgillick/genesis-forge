import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { AppStatus } from "../shared/api";
import { REFRESH_MS } from "./refresh";
import type { UnsavedEdits } from "./useUnsavedEdits";

/**
 * Tells the server that this page is open, warns before closing it would stop a run, and quits the
 * studio.
 */
export function useLifetime({ hasEdits, setHasEdits, confirmLeave }: UnsavedEdits, onError: (message: string) => void) {
  const [status, setStatus] = useState<AppStatus>({ training: false, closing_stops_training: false });
  // Whether the dialog that asks about stopping the run is open
  const [asking, setAsking] = useState(false);
  const [stopped, setStopped] = useState(false);
  const pageId = useRef("");
  const closingStopsTraining = status.closing_stops_training;
  const warns = useRef(false);
  warns.current = closingStopsTraining;

  useEffect(() => {
    if (stopped) return;
    const checkIn = async () => {
      // If the server doesn't reply, keep what it said last
      const latest = await api.checkIn(pageId.current, hasEdits.current).catch(() => null);
      if (latest) setStatus(latest);
    };
    const open = () => {
      // crypto.randomUUID is missing when the studio is opened by its network address
      pageId.current = `${Date.now()}-${Math.random()}`;
      checkIn();
    };
    const onHide = () => {
      // The browser only asks before closing a page that's been clicked or typed in
      const canAsk = navigator.userActivation?.hasBeenActive ?? false;
      api.sayClosed(pageId.current, warns.current && canAsk);
    };
    const onShow = (event: PageTransitionEvent) => {
      // Back from the browser's cache, after the server was told it had closed
      if (event.persisted) open();
    };
    open();
    const timer = setInterval(checkIn, REFRESH_MS);
    window.addEventListener("pagehide", onHide);
    window.addEventListener("pageshow", onShow);
    return () => {
      clearInterval(timer);
      window.removeEventListener("pagehide", onHide);
      window.removeEventListener("pageshow", onShow);
    };
  }, [hasEdits, stopped]);

  useEffect(() => {
    if (!closingStopsTraining || stopped) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      // The browser's own question can't mention training. Timers wait until it's answered, so
      // this runs if the person stays.
      setTimeout(() => setAsking(true));
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [closingStopsTraining, stopped]);

  const quit = useCallback(async () => {
    setAsking(false);
    const mayLeave = confirmLeave();
    if (!mayLeave) return;
    try {
      await api.quit();
    } catch (error) {
      onError(errorMessage(error));
      return;
    }
    setHasEdits(false);
    setStopped(true);
    // Works in an app window. The browser ignores it in a tab, which then shows StoppedPage.
    window.close();
  }, [confirmLeave, setHasEdits, onError]);

  /** Quit the studio, after asking if that would stop a run. */
  const askToQuit = () => {
    if (status.training) setAsking(true);
    else quit();
  };
  const stopAsking = () => setAsking(false);

  return { closingStopsTraining, asking, stopped, askToQuit, stopAsking, quit };
}
