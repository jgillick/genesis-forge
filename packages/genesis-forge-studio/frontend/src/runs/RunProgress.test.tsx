import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { Run } from "../shared/api";
import { RunProgress } from "./RunProgress";

const run = { status: "running", iteration: 5, max_iterations: 155, num_envs: 16, eta: "0:05:46" } as Run;

it("shows how long the latest iteration took", () => {
  render(<RunProgress run={{ ...run, iteration_sec: 2.3 }} />);
  expect(screen.getByText("· 2.30s per iteration")).toBeTruthy();
  expect(screen.getByText("ETA 0:05:46")).toBeTruthy();
});

it("leaves the time out until an iteration is done", () => {
  render(<RunProgress run={{ ...run, iteration: 0, iteration_sec: null }} />);
  expect(screen.queryByText(/per iteration/)).toBeNull();
});
