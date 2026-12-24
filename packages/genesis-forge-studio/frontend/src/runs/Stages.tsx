// The steps of something slow, like Genesis building a robot, and how long the current one has taken
import { useEffect, useState } from "react";

const CLOCK_TICK_MS = 1000;

export interface Stage {
  id: string;
  label: string;
  /** Why the stage can take a while. It shows while the stage is the current one. */
  hint?: string;
}

interface StageListProps {
  stages: Stage[];
  /** The id of the current stage */
  current: string;
  /** When the current stage started, in epoch seconds, if known */
  since: number | null;
}

function stageState(index: number, currentIndex: number): "done" | "current" | "todo" {
  if (index < currentIndex) return "done";
  if (index === currentIndex) return "current";
  return "todo";
}

/** The stages in order. Finished ones have a tick, and the current one shows its time so far. */
export function StageList({ stages, current, since }: StageListProps) {
  const currentIndex = stages.findIndex((stage) => stage.id === current);
  return (
    <ol className="stage-list">
      {stages.map((stage, index) => {
        const state = stageState(index, currentIndex);
        const isCurrent = state === "current";
        return (
          <li key={stage.id} className={`stage ${state}`} aria-current={isCurrent ? "step" : undefined}>
            <span className="stage-mark" aria-hidden>
              {state === "done" ? "✓" : ""}
            </span>
            <span className="stage-text">
              <span className="stage-label">
                {stage.label}
                {isCurrent && since !== null && <Elapsed since={since} />}
              </span>
              {isCurrent && stage.hint && <span className="stage-hint">{stage.hint}</span>}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

const epochSeconds = () => Date.now() / 1000;

/** The time since `since`, in epoch seconds, counting up as minutes and seconds. */
function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(epochSeconds);
  useEffect(() => {
    const timer = setInterval(() => setNow(epochSeconds()), CLOCK_TICK_MS);
    return () => clearInterval(timer);
  }, []);
  // The server's clock can be a little ahead of the browser's, so don't go below 0
  const elapsed = Math.max(0, Math.floor(now - since));
  const minutes = Math.floor(elapsed / 60);
  const seconds = String(elapsed % 60).padStart(2, "0");
  return <span className="stage-elapsed">{`${minutes}:${seconds}`}</span>;
}
