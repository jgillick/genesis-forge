import { useEffect, useState } from "react";
import { api, Rays } from "../shared/api";

// How long to wait after a change to a pattern before asking Genesis for its rays
const RAYS_DEBOUNCE_MS = 300;

/** The rays of a pattern, from Genesis. Null until they arrive, or if Genesis can't make them. */
export function useRays(pattern: Record<string, unknown>): Rays | null {
  const [rays, setRays] = useState<Rays | null>(null);
  // Every spec edit makes a new pattern object, so compare patterns as JSON
  const patternJson = JSON.stringify(pattern);
  useEffect(() => {
    let isCurrent = true;
    const show = (next: Rays | null) => {
      if (isCurrent) setRays(next);
    };
    const timer = setTimeout(() => {
      api.rays(pattern).then(show, () => show(null));
    }, RAYS_DEBOUNCE_MS);
    return () => {
      isCurrent = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [patternJson]);
  return rays;
}
