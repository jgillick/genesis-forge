import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { api } from "../shared/api";
import type { Run, SpecData } from "../shared/api";
import { BuilderContext } from "./BuilderContext";
import type { BuilderContextValue } from "./BuilderContext";
import { DeleteSpec } from "./DeleteSpec";

afterEach(() => vi.restoreAllMocks());

function openDelete(runs: Partial<Run>[] = []) {
  vi.spyOn(api, "runs").mockResolvedValue(runs as Run[]);
  const onDeleted = vi.fn();
  const onClose = vi.fn();
  const context = { experimentId: "spec:specs/go2.json", spec: { name: "Go2" } as SpecData };
  render(
    <BuilderContext.Provider value={context as BuilderContextValue}>
      <DeleteSpec onDeleted={onDeleted} onClose={onClose} />
    </BuilderContext.Provider>,
  );
  return { onDeleted, onClose };
}

it("deletes the experiment only after you confirm", async () => {
  const deleteSpec = vi.spyOn(api, "deleteSpec").mockResolvedValue({ path: "/w/specs/go2.json" });
  const { onDeleted } = openDelete([{ id: "a" }, { id: "b" }]);
  expect(await screen.findByLabelText(/2 past runs/)).toBeTruthy();
  expect(deleteSpec).not.toHaveBeenCalled();

  fireEvent.click(screen.getByText("Delete experiment"));
  await waitFor(() => expect(onDeleted).toHaveBeenCalledOnce());
  expect(deleteSpec).toHaveBeenCalledWith("spec:specs/go2.json", false);
});

it("says why it couldn't be deleted", async () => {
  vi.spyOn(api, "deleteSpec").mockRejectedValue(new Error("Go2 is training."));
  const { onDeleted } = openDelete();
  fireEvent.click(screen.getByText("Delete experiment"));
  expect(await screen.findByText("Go2 is training.")).toBeTruthy();
  expect(onDeleted).not.toHaveBeenCalled();
});

it("deletes the runs too when you ask", async () => {
  const deleteSpec = vi.spyOn(api, "deleteSpec").mockResolvedValue({ path: "/w/specs/go2.json" });
  openDelete([{ id: "a" }]);
  fireEvent.click(await screen.findByLabelText(/Also delete its 1 past run/));
  fireEvent.click(screen.getByText("Delete it and its 1 past run"));
  await waitFor(() => expect(deleteSpec).toHaveBeenCalledWith("spec:specs/go2.json", true));
});

it("stays open until the delete is done, since closing it wouldn't stop that", async () => {
  vi.spyOn(api, "deleteSpec").mockReturnValue(new Promise(() => {}));
  const { onClose } = openDelete();
  const cancel = () => fireEvent(screen.getByRole("dialog"), new Event("cancel", { cancelable: true }));
  cancel();
  expect(onClose).toHaveBeenCalledOnce();

  fireEvent.click(screen.getByText("Delete experiment"));
  cancel();
  expect(onClose).toHaveBeenCalledOnce();
  expect((screen.getByText("Cancel") as HTMLButtonElement).disabled).toBe(true);
});
