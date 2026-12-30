import { useEffect, useState } from "react";

const STORAGE_KEY = "gf-studio.panel-width";

/** The width you've dragged the panel to, in pixels, or null for the default. It's the same for every part and spec. */
export function usePanelWidth() {
  const [width, setWidth] = useState<number | null>(() => Number(localStorage.getItem(STORAGE_KEY)) || null);
  useEffect(() => {
    if (width === null) localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, String(width));
  }, [width]);
  return [width, setWidth] as const;
}
