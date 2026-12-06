// The steps of something slow, like Genesis building a robot, with how long the current one has taken
import { useEffect, useState } from "react";

export interface Stage {
  id: string;
  label: string;
  /** Why it can take a while, shown while it's the current one */
  hint?: string;
}

/**
 * The stages in order: the ones before the current one ticked off, the current one with how
 * long it's taken so far, and the ones after it still to come.
 */
export function StageList({ stages, current, since }: { stages: Stage[]; current: string; since: number | null }) {
  const at = stages.findIndex((s) => s.id === current);
  return (
    <ol className="stage-list">
      {stages.map((stage, i) => {
        const state = i < at ? "done" : i === at ? "current" : "todo";
        return (
          <li key={stage.id} className={`stage ${state}`}>
            <span className="stage-mark" aria-hidden>
              {state === "done" ? "✓" : ""}
            </span>
            <span className="stage-text">
              <span className="stage-label">
                {stage.label}
                {state === "current" && since !== null && <Elapsed since={since} />}
              </span>
              {state === "current" && stage.hint && <span className="stage-hint">{stage.hint}</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

/** The time since ``since``, in epoch seconds, counting up. */
function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, []);
  // The server's clock can be a little ahead of this one
  const seconds = Math.max(0, Math.floor(now - since));
  const m = Math.floor(seconds / 60);
  const s = String(seconds % 60).padStart(2, "0");
  return <span className="stage-elapsed">{`${m}:${s}`}</span>;
}
