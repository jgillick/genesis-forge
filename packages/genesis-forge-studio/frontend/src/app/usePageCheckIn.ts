import { useCallback, useEffect, useRef, useState } from "react";
import type { MutableRefObject } from "react";
import { api } from "../shared/api";
import type { AppStatus } from "../shared/api";
import { REFRESH_MS } from "./refresh";

// How many check-ins in a row can go unanswered before the page says so
const MAX_MISSED = 3;

const NOTHING_RUNNING: AppStatus = { training: false, closing_stops_training: false, others_have_edits: false };

/**
 * Tells the server every few seconds that this page is open, and when it closes.
 *
 * @param hasEdits Whether the page has unsaved edits
 * @param stopped Whether the studio has quit, so there's nothing to tell any more
 */
export function usePageCheckIn(hasEdits: MutableRefObject<boolean>, stopped: boolean) {
  const [status, setStatus] = useState(NOTHING_RUNNING);
  const [missed, setMissed] = useState(0);
  const pageId = useRef("");
  const warns = useRef(false);
  const isAnswering = missed < MAX_MISSED;
  const closingStopsTraining = isAnswering && status.closing_stops_training;
  useEffect(() => {
    warns.current = closingStopsTraining;
  }, [closingStopsTraining]);

  /** Returns what the server says, or null if it doesn't reply. It can take forever without a `signal`. */
  const checkIn = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const latest = await api.checkIn(pageId.current, hasEdits.current, signal);
        setStatus(latest);
        setMissed(0);
        return latest;
      } catch {
        setMissed((count) => count + 1);
        return null;
      }
    },
    [hasEdits],
  );

  /** Tell the server that this page is about to close. Only for closing that stops no run. */
  const leave = useCallback(async () => {
    try {
      await api.sayClosedAndWait(pageId.current);
    } catch {
      // It quit or it's stuck, and the page should close either way
    }
  }, []);

  useEffect(() => {
    if (stopped) return;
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
    const timer = setInterval(() => checkIn(), REFRESH_MS);
    window.addEventListener("pagehide", onHide);
    window.addEventListener("pageshow", onShow);
    return () => {
      clearInterval(timer);
      window.removeEventListener("pagehide", onHide);
      window.removeEventListener("pageshow", onShow);
    };
  }, [checkIn, stopped]);

  return { status, isAnswering, closingStopsTraining, checkIn, leave };
}
