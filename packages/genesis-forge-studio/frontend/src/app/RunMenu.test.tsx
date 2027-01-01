import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { Run } from "../shared/api";
import { RunMenu } from "./RunMenu";

// jsdom has no layout, so it has no scrolling
Element.prototype.scrollIntoView = () => {};

const makeRun = (id: string, changes: Partial<Run> = {}) => {
  const created = Date.now() / 1000;
  const times = { created_at: created, started_at: created, ended_at: created + 2520, idle_sec: 0 };
  return { id, status: "completed", iteration: 1500, max_iterations: 1500, ...times, ...changes } as Run;
};

function openMenu(runs: Run[], selected: Run) {
  const onSelect = vi.fn();
  render(<RunMenu runs={runs} selected={selected} onSelect={onSelect} />);
  const button = screen.getByRole("button", { name: /Today/ });
  fireEvent.click(button);
  const rows = within(screen.getByRole("navigation", { name: "Runs" })).getAllByRole("button");
  return { onSelect, button, rows };
}

it("lists the runs, and shows the one you pick", () => {
  const newest = makeRun("b", { status: "stopped", iteration: 310 });
  const oldest = makeRun("a");
  const { onSelect, button, rows } = openMenu([newest, oldest], newest);
  expect(screen.getByText("Run 2 of 2")).toBeTruthy();
  expect(rows[0].getAttribute("aria-current")).toBe("true");
  expect(rows[0].textContent).toContain("Stopped");
  expect(rows[1].textContent).toContain("42m 0s");

  fireEvent.click(rows[1]);
  expect(onSelect).toHaveBeenCalledWith("a");
  expect(screen.queryByRole("navigation")).toBeNull();
  expect(document.activeElement).toBe(button);
});

it("goes to the run that's training from another one", () => {
  const training = makeRun("b", { status: "running", iteration: 20, eta: "0:12:07" });
  const older = makeRun("a");
  const { onSelect, rows } = openMenu([training, older], older);
  expect(rows[0].textContent).toContain("0:12:07 left");
  fireEvent.click(screen.getByRole("button", { name: /Go to the run/ }));
  expect(onSelect).toHaveBeenCalledWith("b");
});

it("has no button to the run that's training when you're looking at it", () => {
  const training = makeRun("a", { status: "running" });
  openMenu([training], training);
  expect(screen.queryByText(/Go to the run/)).toBeNull();
  expect(screen.queryByText(/Run 1 of/)).toBeNull();
});
