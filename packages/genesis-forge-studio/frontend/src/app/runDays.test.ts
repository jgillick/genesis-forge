import { expect, it } from "vitest";
import type { Run, RunStatus } from "../shared/api";
import { groupRuns } from "./runDays";

const now = new Date(2026, 11, 30, 9, 0);

const makeRun = (id: string, created: Date, status: RunStatus = "completed") =>
  ({ id, status, created_at: created.getTime() / 1000 }) as Run;

const shown = (runs: Run[]) =>
  groupRuns(runs, now).map((group) => [group.heading, group.runs.map(({ id }) => id).join(" ")]);

it("puts runs under the day they were started", () => {
  const runs = [
    makeRun("d", new Date(2026, 11, 30, 0, 1)),
    makeRun("c", new Date(2026, 11, 29, 23, 59)),
    makeRun("b", new Date(2026, 11, 29, 0, 1)),
    makeRun("a", new Date(2025, 11, 30, 9, 0)),
  ];
  const lastYear = new Date(2025, 11, 30).toLocaleDateString(undefined, { dateStyle: "medium" });
  expect(shown(runs)).toEqual([
    ["Today", "d"],
    ["Yesterday", "c b"],
    [lastYear, "a"],
  ]);
});

it("puts the run that's training first, then the ones waiting, in the order they were started", () => {
  const runs = [
    makeRun("e", new Date(2026, 11, 30, 8, 0), "queued"),
    makeRun("d", new Date(2026, 11, 30, 7, 0), "queued"),
    makeRun("c", new Date(2026, 11, 30, 6, 0), "stopped"),
    // A resumed run is older than the ones after it
    makeRun("b", new Date(2026, 11, 29, 6, 0), "running"),
    makeRun("a", new Date(2026, 11, 29, 5, 0)),
  ];
  expect(shown(runs)).toEqual([
    ["In progress", "b d e"],
    ["Today", "c"],
    ["Yesterday", "a"],
  ]);
});
