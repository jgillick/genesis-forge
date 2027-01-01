import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Experiment } from "../shared/api";
import { BuilderContext } from "./BuilderContext";
import type { BuilderContextValue } from "./BuilderContext";
import { DuplicateSpec } from "./DuplicateSpec";

afterEach(() => vi.restoreAllMocks());

const copy = { id: "spec:specs/Go2-copy.json" } as Experiment;

function openDuplicate(dirty: boolean, canSave = true) {
  const newSpec = vi.spyOn(api, "newSpec").mockResolvedValue(copy);
  const save = vi.fn().mockResolvedValue(canSave);
  const onCreated = vi.fn();
  const builder = { spec: { name: "Go2" }, experimentId: "spec:specs/go2.json" } as unknown as BuilderContextValue;
  render(
    <BuilderContext.Provider value={builder}>
      <DuplicateSpec file={{ dirty, save }} onCreated={onCreated} onClose={() => {}} />
    </BuilderContext.Provider>,
  );
  return { newSpec, save, onCreated };
}

it("copies the spec under a new name, and opens the copy", async () => {
  const { newSpec, save, onCreated } = openDuplicate(false);
  fireEvent.click(screen.getByText("Duplicate"));
  await waitFor(() => expect(onCreated).toHaveBeenCalledWith(copy));
  expect(newSpec).toHaveBeenCalledWith("Go2 copy", "spec:specs/go2.json");
  expect(save).not.toHaveBeenCalled();
});

it("saves your changes first, so the copy has them", async () => {
  const { newSpec, save } = openDuplicate(true);
  fireEvent.click(screen.getByText("Save and duplicate"));
  await waitFor(() => expect(newSpec).toHaveBeenCalled());
  expect(save.mock.invocationCallOrder[0]).toBeLessThan(newSpec.mock.invocationCallOrder[0]);
});

it("makes no copy when your changes can't be saved", async () => {
  const { newSpec } = openDuplicate(true, false);
  fireEvent.click(screen.getByText("Save and duplicate"));
  expect(await screen.findByRole("alert")).toBeTruthy();
  expect(newSpec).not.toHaveBeenCalled();
});
