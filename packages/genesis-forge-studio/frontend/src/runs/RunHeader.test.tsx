import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Run, TrainedWith } from "../shared/api";
import { RunHeader } from "./RunHeader";

afterEach(() => vi.restoreAllMocks());

const run = { id: "r", status: "stopped", experiment_kind: "spec", iteration: 101, max_iterations: 350 } as Run;

function openHeader(changes: Partial<Run>) {
  const checkpoints = [{ iteration: 100, file: "model_100.pt" }];
  vi.spyOn(api, "trainedWith").mockResolvedValue({ checkpoints } as TrainedWith);
  render(
    <RunHeader run={{ ...run, num_envs: 16, device: "cpu", ...changes }} onChange={vi.fn()} onDeployOpen={vi.fn()} />,
  );
}

it.each(["stopped", "failed", "interrupted"] as const)("offers to resume a run that was %s", async (status) => {
  openHeader({ status });
  expect(await screen.findByText("Resume")).toBeTruthy();
});

it.each([{ status: "queued" }, { status: "running" }, { status: "completed" }, { experiment_kind: "code" }] as const)(
  "doesn't offer to resume with %o",
  async (changes) => {
    openHeader(changes);
    await waitFor(() => expect(screen.getByText("Run r")).toBeTruthy());
    expect(screen.queryByText("Resume")).toBeNull();
  },
);
