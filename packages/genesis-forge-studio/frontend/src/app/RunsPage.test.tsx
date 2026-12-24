import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Experiment, Run, TrainedWith } from "../shared/api";
import { RunsPage } from "./RunsPage";

vi.mock("../runs/RunMetrics", () => ({ RunMetrics: () => null }));

const runWithId = (id: string) =>
  ({
    id,
    experiment_kind: "spec",
    status: "completed",
    num_envs: 16,
    max_iterations: 100,
    iteration: 100,
    device: "cpu",
    command: [],
  }) as unknown as Run;

beforeEach(() => {
  // jsdom doesn't have one
  vi.stubGlobal(
    "EventSource",
    class {
      addEventListener() {}
      close() {}
    },
  );
  vi.spyOn(api, "trainedWith").mockResolvedValue({ checkpoints: [], git: [] } as unknown as TrainedWith);
  vi.spyOn(api, "videos").mockResolvedValue([]);
});

/** The runs page, showing the newest run until one is selected, like the app does. */
function Page({ runs }: { runs: Run[] }) {
  const [selectedId, setSelectedId] = useState<string>();
  const props = {
    experiment: {} as Experiment,
    runs,
    selectedRun: runs.find(({ id }) => id === selectedId) ?? runs[0],
    closingStopsTraining: false,
    onSelect: setSelectedId,
    onRunChange: () => undefined,
  };
  return <RunsPage {...props} />;
}

it("shows the newest run, unless you're deploying one", async () => {
  const [first, second, third] = ["first", "second", "third"].map(runWithId);
  const { rerender } = render(<Page runs={[first]} />);
  rerender(<Page runs={[second, first]} />);
  expect(screen.queryByText("Run second")).toBeTruthy();

  fireEvent.click(screen.getByText("Deploy"));
  await screen.findByRole("dialog");
  rerender(<Page runs={[third, second, first]} />);
  expect(screen.queryByRole("dialog")).toBeTruthy();
  expect(screen.queryByText("Run second")).toBeTruthy();
});
