import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Run, TrainedWith } from "../shared/api";
import { ResumeButton } from "./ResumeButton";

afterEach(() => vi.restoreAllMocks());

const run = { id: "r", status: "stopped", max_iterations: 350 } as Run;

function openWith(...iterations: number[]) {
  const checkpoints = iterations.map((iteration) => ({ iteration, file: `model_${iteration}.pt` }));
  const trainedWith = vi.spyOn(api, "trainedWith").mockResolvedValue({ checkpoints } as TrainedWith);
  const onResumed = vi.fn();
  render(<ResumeButton run={run} onResumed={onResumed} />);
  return { trainedWith, onResumed };
}

it("resumes the run from its latest checkpoint", async () => {
  const resumed = { ...run, status: "queued" } as Run;
  vi.spyOn(api, "resumeRun").mockResolvedValue(resumed);
  const { onResumed } = openWith(0, 100);
  const button = await screen.findByText("Resume");
  expect(button.title).toContain("iteration 100");
  fireEvent.click(button);
  await waitFor(() => expect(onResumed).toHaveBeenCalledWith(resumed));
});

it("says why a run couldn't be resumed", async () => {
  vi.spyOn(api, "resumeRun").mockRejectedValue(new Error("no such file"));
  openWith(100);
  fireEvent.click(await screen.findByText("Resume"));
  expect((await screen.findByRole("alert")).textContent).toContain("no such file");
});

it.each([[[]], [[0, 349]]])("has no button when there's nothing to go on with", async (iterations) => {
  const { trainedWith } = openWith(...iterations);
  await waitFor(() => expect(trainedWith).toHaveBeenCalled());
  expect(screen.queryByText("Resume")).toBeNull();
});
