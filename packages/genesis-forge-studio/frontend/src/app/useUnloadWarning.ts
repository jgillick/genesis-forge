import { useEffect } from "react";

/**
 * Has the browser ask before this page closes.
 *
 * @param active Whether to ask
 * @param onStay Called if the person stays on the page
 */
export function useUnloadWarning(active: boolean, onStay: () => void) {
  useEffect(() => {
    if (!active) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      // Timers wait until the browser's question is answered, so this only runs if the person stays
      setTimeout(onStay);
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [active, onStay]);
}
