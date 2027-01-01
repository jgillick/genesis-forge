// When runs were started, in words, and grouping them by it
import { fromEpochSeconds, isActive } from "../shared/api";
import type { Run } from "../shared/api";

export interface RunGroup {
  heading: string;
  runs: Run[];
}

/** The day a run was started, like "Today", "Yesterday" or "Mon, Dec 28". Another year's has the year too. */
export function dayOf(run: Run, now = new Date()): string {
  const created = fromEpochSeconds(run.created_at);
  const yesterday = new Date(now);
  yesterday.setDate(now.getDate() - 1);
  const isToday = created.toDateString() === now.toDateString();
  const isYesterday = created.toDateString() === yesterday.toDateString();
  if (isToday) return "Today";
  if (isYesterday) return "Yesterday";
  const isThisYear = created.getFullYear() === now.getFullYear();
  if (isThisYear) return created.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
  return created.toLocaleDateString(undefined, { dateStyle: "medium" });
}

/** The time of day a run was started, like "3:12 PM". */
export const timeOf = (run: Run) =>
  fromEpochSeconds(run.created_at).toLocaleTimeString(undefined, { timeStyle: "short" });

/** Runs, newest first, under the day each was started. The ones training or waiting to are above the rest. */
export function groupRuns(runs: Run[], now = new Date()): RunGroup[] {
  const running = runs.filter(({ status }) => status === "running");
  const queued = runs.filter(({ status }) => status === "queued");
  // The run that's been waiting the longest is usually next
  const active = [...running, ...queued.reverse()];
  const groups: RunGroup[] = active.length ? [{ heading: "In progress", runs: active }] : [];
  const ended = runs.filter((run) => !isActive(run));
  for (const run of ended) {
    const heading = dayOf(run, now);
    const latest = groups[groups.length - 1];
    if (latest?.heading === heading) latest.runs.push(run);
    else groups.push({ heading, runs: [run] });
  }
  return groups;
}
