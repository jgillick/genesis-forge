// How a run's status, times and metrics are worded on its page
import type { Run } from "../shared/api";

/** What the run is doing or how it ended, in a few words. */
export function progressNote(run: Run): string {
  switch (run.status) {
    case "queued":
      return "Waiting for the run before it to finish";
    case "running":
      if (run.eta) return `ETA ${run.eta}`;
      // During a stage, the list of stages says what the run is doing
      return run.stage ? "" : "Starting…";
    case "completed":
      return `Finished in ${duration(run)}`;
    case "failed":
      return `Failed with exit code ${run.exit_code} after ${duration(run)}. See the output below.`;
    case "stopped":
      return `Stopped after ${duration(run)}`;
    case "interrupted":
      return "The studio stopped while this run was going";
  }
}

/** How long a finished run took, like "1h 5m" or "40s". */
export function duration(run: Run): string {
  if (!run.started_at || !run.ended_at) return "—";
  const seconds = Math.round(run.ended_at - run.started_at - run.idle_sec);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secondsLeft = seconds % 60;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${secondsLeft}s`;
  return `${secondsLeft}s`;
}

/** How far a run is, like "310/1,500". */
export function iterationsText(run: Run): string {
  const total = run.total_iterations ?? run.max_iterations;
  return `${run.iteration.toLocaleString()}/${total.toLocaleString()}`;
}

/** A tag without its group, like "height_target" for "Rewards / height_target". */
export function shortTag(tag: string, group: string): string {
  // The server puts tags that have no group of their own in "Other"
  if (group === "Other") return tag;
  const name = tag.slice(tag.indexOf("/") + 1).trim();
  return name || tag;
}
