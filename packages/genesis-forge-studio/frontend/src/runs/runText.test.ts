import { expect, it } from "vitest";
import type { Run } from "../shared/api";
import { progressNote } from "./runText";

const run = { status: "completed", started_at: 1000, ended_at: 1000 + 3900, idle_sec: 0 } as Run;

it("says how long a run took", () => {
  expect(progressNote(run)).toBe("Finished in 1h 5m");
  expect(progressNote({ ...run, status: "stopped", ended_at: 1040 })).toBe("Stopped after 40s");
});

it("leaves out the time before a run was resumed", () => {
  expect(progressNote({ ...run, idle_sec: 3600 })).toBe("Finished in 5m 0s");
});
