import { act, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { useOpenPage } from "./useOpenPage";
import { useUnsavedEdits } from "./useUnsavedEdits";

it("still has unsaved edits after you pick the spec that's already open", () => {
  const { result } = renderHook(() => {
    const unsavedEdits = useUnsavedEdits();
    return { unsavedEdits, page: useOpenPage(unsavedEdits) };
  });
  act(() => result.current.page.openExperiment("spec:a"));
  result.current.unsavedEdits.setHasEdits(true);
  act(() => result.current.page.openExperiment("spec:a"));
  expect(result.current.unsavedEdits.hasEdits.current).toBe(true);

  vi.spyOn(window, "confirm").mockReturnValue(true);
  act(() => result.current.page.openExperiment("spec:b"));
  expect(result.current.unsavedEdits.hasEdits.current).toBe(false);
});
