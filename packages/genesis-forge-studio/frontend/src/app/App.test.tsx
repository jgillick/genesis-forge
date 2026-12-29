import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Experiment, WorkspaceInfo } from "../shared/api";
import { App } from "./App";

const GO2 = { id: "spec:specs/go2.json", kind: "spec", name: "go2" } as unknown as Experiment;

vi.mock("../builder/Builder", () => ({ Builder: () => null }));
vi.mock("./RunsPage", () => ({ RunsPage: () => null }));
vi.mock("./LaunchForm", () => ({ LaunchForm: () => null }));
vi.mock("./ExperimentPicker", () => ({ ExperimentPicker: () => null }));
vi.mock("./useWorkspace", () => ({
  useWorkspace: () => ({ workspaceInfo: { workspace: "/work" } as WorkspaceInfo }),
  useWorkspaceChecks: () => undefined,
}));
vi.mock("./useExperiments", () => ({ useExperiments: () => ({ experiments: [GO2], examples: [], loaded: true }) }));
vi.mock("./useRuns", () => ({ useRuns: () => ({ runs: [] }) }));

beforeEach(() => {
  location.hash = `experiment=${encodeURIComponent(GO2.id)}`;
});

it("counts as looking at an experiment's runs only while they're shown", async () => {
  vi.spyOn(document, "hasFocus").mockReturnValue(true);
  const checkIn = vi.spyOn(api, "checkIn").mockResolvedValue({
    training: true,
    closing_stops_training: false,
    others_have_edits: false,
    alerts: true,
  });
  render(<App />);
  const lastWatching = () => checkIn.mock.lastCall?.[2];
  await waitFor(() => expect(checkIn).toHaveBeenCalled());
  expect(lastWatching()).toBeNull();
  await act(async () => fireEvent.click(screen.getByText("Runs")));
  expect(lastWatching()).toBe(GO2.id);
  await act(async () => fireEvent.click(screen.getByText("Build")));
  expect(lastWatching()).toBeNull();
});
