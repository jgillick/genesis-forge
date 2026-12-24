import { useState } from "react";
import type { GizmoMode } from "./gizmo";

/**
 * How the 3D view shows the robot. Hiding links and X-ray are for reaching sensors behind a panel.
 * The spec doesn't save any of these settings.
 */
export function useViewSettings() {
  const [mode, setMode] = useState<GizmoMode>("translate");
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [xray, setXray] = useState(false);

  const toggleHidden = (link: string) => {
    const next = new Set(hidden);
    const wasHidden = next.delete(link);
    if (!wasHidden) next.add(link);
    setHidden(next);
  };
  const showAll = () => setHidden(new Set());

  return { mode, setMode, hidden, toggleHidden, showAll, xray, setXray };
}

export type ViewSettings = ReturnType<typeof useViewSettings>;
