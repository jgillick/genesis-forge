import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { Experiment } from "../shared/api";
import { LaunchForm } from "./LaunchForm";

const experiment = {
  id: "spec:walk",
  kind: "spec",
  name: "walk",
  defaults: { num_envs: 16, max_iterations: 1 },
} as unknown as Experiment;

const showForm = (missingParts: string[]) =>
  render(
    <LaunchForm
      experiment={experiment}
      missingParts={missingParts}
      onStarted={vi.fn()}
      onError={vi.fn()}
      alerts={false}
      onAlertsChange={vi.fn()}
    />,
  );

it("can't train until every needed part is filled in", () => {
  const { unmount } = showForm(["Add a reward"]);
  expect(screen.getByText("1 part to fill in")).toBeTruthy();
  expect(screen.getByRole<HTMLButtonElement>("button", { name: /Train/ }).disabled).toBe(true);
  unmount();
  showForm([]);
  expect(screen.getByRole<HTMLButtonElement>("button", { name: /Train/ }).disabled).toBe(false);
});
