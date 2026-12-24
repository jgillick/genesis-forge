import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Deployed, Run, TrainedWith } from "../shared/api";
import { DeployDialog } from "./DeployDialog";
import { RunHeader } from "./RunHeader";

const run = {
  id: "r",
  experiment_kind: "spec",
  name: "walk",
  status: "completed",
  num_envs: 16,
  device: "cpu",
  iteration: 100,
} as Run;

const CHECKPOINTS = [
  { iteration: 0, file: "model_0.pt" },
  { iteration: 100, file: "model_100.pt" },
];

function haveCheckpoints(checkpoints: TrainedWith["checkpoints"]) {
  vi.spyOn(api, "trainedWith").mockResolvedValue({ checkpoints } as TrainedWith);
}

// jsdom can't download, so note what would have been
const downloaded: string[] = [];
beforeEach(() => {
  downloaded.length = 0;
  localStorage.clear();
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
    downloaded.push(this.getAttribute("href") ?? "");
  });
});

it("downloads the starter kit of the latest checkpoint, and shows its warnings", async () => {
  haveCheckpoints(CHECKPOINTS);
  const warning = "velocity: Most robots can't measure it.";
  const deploy = vi.spyOn(api, "deployRun").mockResolvedValue({ file: "walk.zip", warnings: [warning] });
  render(<DeployDialog run={run} onClose={() => undefined} />);
  await screen.findByText("Iteration 100 (latest)");
  fireEvent.click(screen.getByText("Download"));
  await screen.findByText(warning);
  expect(deploy).toHaveBeenCalledWith("r", "model_100.pt", "starter_kit");
  expect(downloaded).toEqual(["/api/runs/r/deploy/model_100.pt/walk.zip"]);
});

it("downloads the bundle of the checkpoint you pick", async () => {
  haveCheckpoints(CHECKPOINTS);
  const deploy = vi.spyOn(api, "deployRun").mockResolvedValue({ file: "walk.gfb", warnings: [] });
  render(<DeployDialog run={run} onClose={() => undefined} />);
  fireEvent.change(await screen.findByRole("combobox"), { target: { value: "model_0.pt" } });
  fireEvent.click(screen.getByText("Bundle only"));
  fireEvent.click(screen.getByText("Download"));
  await waitFor(() => expect(downloaded).toEqual(["/api/runs/r/deploy/model_0.pt/walk.gfb"]));
  expect(deploy).toHaveBeenCalledWith("r", "model_0.pt", "bundle");
});

it("starts with the starter kit, then with what you picked last time", async () => {
  haveCheckpoints(CHECKPOINTS);
  const isPicked = (name: RegExp) => screen.getByRole<HTMLInputElement>("radio", { name }).checked;

  const { unmount } = render(<DeployDialog run={run} onClose={() => undefined} />);
  await screen.findByRole("combobox");
  expect(isPicked(/Robot starter kit/)).toBe(true);
  fireEvent.click(screen.getByText("Bundle only"));
  unmount();

  render(<DeployDialog run={run} onClose={() => undefined} />);
  await screen.findByRole("combobox");
  expect(isPicked(/Bundle only/)).toBe(true);
});

it("says why an export failed, and downloads nothing", async () => {
  haveCheckpoints(CHECKPOINTS);
  vi.spyOn(api, "deployRun").mockRejectedValue(new Error("The exported policy doesn't match"));
  render(<DeployDialog run={run} onClose={() => undefined} />);
  await screen.findByRole("combobox");
  fireEvent.click(screen.getByText("Download"));
  expect((await screen.findByRole("alert")).textContent).toContain("doesn't match");
  expect(downloaded).toEqual([]);
});

it("can't change what's being exported, and downloads nothing once it's closed", async () => {
  haveCheckpoints(CHECKPOINTS);
  let finish: (deployed: Deployed) => void = () => undefined;
  vi.spyOn(api, "deployRun").mockReturnValue(new Promise((resolve) => (finish = resolve)));
  const { unmount } = render(<DeployDialog run={run} onClose={() => undefined} />);
  const checkpoint = await screen.findByRole<HTMLSelectElement>("combobox");
  const contents = screen.getByRole<HTMLFieldSetElement>("group");
  expect([checkpoint.disabled, contents.disabled]).toEqual([false, false]);
  fireEvent.click(screen.getByText("Download"));
  expect([checkpoint.disabled, contents.disabled]).toEqual([true, true]);

  unmount();
  await act(async () => finish({ file: "walk.zip", warnings: [] }));
  expect(downloaded).toEqual([]);
});

it("can't export a run without a checkpoint", async () => {
  haveCheckpoints([]);
  render(<DeployDialog run={run} onClose={() => undefined} />);
  await screen.findByText(/hasn't saved a checkpoint/);
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Download" }).disabled).toBe(true);
});

it("offers to deploy a spec's run once it has trained", () => {
  const { rerender } = render(<RunHeader run={run} onChange={() => undefined} onDeployOpen={() => undefined} />);
  expect(screen.queryByText("Deploy")).toBeTruthy();
  rerender(<RunHeader run={{ ...run, iteration: 0 }} onChange={() => undefined} onDeployOpen={() => undefined} />);
  expect(screen.queryByText("Deploy")).toBeNull();
  rerender(
    <RunHeader run={{ ...run, experiment_kind: "code" }} onChange={() => undefined} onDeployOpen={() => undefined} />,
  );
  expect(screen.queryByText("Deploy")).toBeNull();
});
