import { useSyncExternalStore } from "react";

// The width at which parts.css stacks the rail, the robot and the panel
const NARROW = "(max-width: 860px)";

function subscribe(onChange: () => void) {
  const query = window.matchMedia(NARROW);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

/** Whether the window is too narrow for a list with its settings beside it. */
export const useIsNarrow = () => useSyncExternalStore(subscribe, () => window.matchMedia(NARROW).matches);
