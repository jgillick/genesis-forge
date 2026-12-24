import { useCallback, useRef } from "react";

/**
 * For requests whose replies can arrive out of order, like when you click two folders quickly.
 * Call the returned function when a request starts. It gives back another function, which says
 * whether that request is still the latest one.
 */
export function useLatestRequest() {
  const latest = useRef(0);
  return useCallback(() => {
    latest.current += 1;
    const thisRequest = latest.current;
    return () => thisRequest === latest.current;
  }, []);
}
