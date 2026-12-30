import { duration, iterationsText } from "../runs/runText";
import type { Run } from "../shared/api";
import { capitalize } from "../shared/words";
import { RunDot } from "./RunDot";
import { dayOf, timeOf } from "./runDays";

interface RunMenuRowProps {
  run: Run;
  isSelected: boolean;
  onPick: () => void;
}

/** A run in the menu: when it was started, how it ended, how far it got and how long it took. */
export function RunMenuRow({ run, isSelected, onPick }: RunMenuRowProps) {
  // A run that's training says how long it has left instead
  const time = run.status === "running" && run.eta ? `${run.eta} left` : duration(run);
  return (
    <button
      className={`nav-item run-menu-row${isSelected ? " selected" : ""}`}
      aria-current={isSelected || undefined}
      title={`${dayOf(run)}, ${timeOf(run)}`}
      onClick={onPick}
    >
      <RunDot run={run} />
      <span className="nav-name">{timeOf(run)}</span>
      <span>{capitalize(run.status)}</span>
      <span className="muted">{iterationsText(run)}</span>
      <span className="muted">{time}</span>
    </button>
  );
}
