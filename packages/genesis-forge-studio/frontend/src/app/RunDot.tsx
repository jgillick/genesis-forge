import { isActive } from "../shared/api";
import type { Run } from "../shared/api";

/** A dot in the color of a run's status. It pulses while the run is training or waiting to. */
export function RunDot({ run }: { run: Run }) {
  return (
    <span
      className={`dot status-${run.status}${isActive(run) ? " pulse" : ""}`}
      role="img"
      aria-label={run.status}
      title={run.status}
    />
  );
}
