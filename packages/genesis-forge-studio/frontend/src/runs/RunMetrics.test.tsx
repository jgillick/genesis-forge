import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Run } from "../shared/api";
import { RunMetrics } from "./RunMetrics";

// jsdom has no canvas to draw a chart on
vi.mock("./Chart", () => ({ Chart: ({ title }: { title: string }) => <div>chart: {title}</div> }));

const GROUPS = [
  { name: "Training", tags: ["Training/mean_reward", "Training/mean_episode_length"] },
  { name: "Loss", tags: ["Loss/value"] },
];

beforeEach(() => {
  localStorage.clear();
  vi.spyOn(api, "scalars").mockResolvedValue({});
});

function haveTags(training: string[]) {
  vi.spyOn(api, "tags").mockResolvedValue({ training, groups: GROUPS });
}

async function showAllMetrics(runId: string) {
  render(<RunMetrics run={{ id: runId, iteration: 1, status: "running" } as Run} />);
  fireEvent.click(screen.getByRole("checkbox"));
  await screen.findByRole("button", { name: /Loss/ });
}

it.each(["Train", "Training"])("names the default charts of a run that logs to %s", async (group) => {
  haveTags([`${group}/mean_reward`, `${group}/mean_episode_length`]);
  render(<RunMetrics run={{ id: "a", iteration: 1, status: "running" } as Run} />);
  await screen.findByText(/\(3\)/);
  expect(screen.getByText("chart: Mean reward")).toBeTruthy();
  expect(screen.getByText("chart: Mean episode length")).toBeTruthy();
});

it("keeps a collapsed group collapsed in other runs, until it's opened again", async () => {
  haveTags(GROUPS[0].tags);
  await showAllMetrics("a");
  expect(screen.getAllByText(/^chart:/)).toHaveLength(3);
  fireEvent.click(screen.getByRole("button", { name: /Training/ }));
  expect(screen.getAllByText(/^chart:/)).toHaveLength(1);

  cleanup();
  await showAllMetrics("b");
  expect(screen.getAllByText(/^chart:/)).toHaveLength(1);
  const training = screen.getByRole("button", { name: /Training/ });
  expect(training.getAttribute("aria-expanded")).toBe("false");
  fireEvent.click(training);
  expect(screen.getAllByText(/^chart:/)).toHaveLength(3);
});

it("shows every group when what's saved can't be read", async () => {
  localStorage.setItem("gf-studio.collapsed-metric-groups", "{nope");
  haveTags(GROUPS[0].tags);
  await showAllMetrics("a");
  expect(screen.getAllByText(/^chart:/)).toHaveLength(3);
});
