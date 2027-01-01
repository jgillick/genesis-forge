import { act, renderHook } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { testSpec } from "../shared/testSpec";
import { useSpecHistory } from "./useSpecHistory";

// Long enough that the next edit is a step of its own to undo
const PAUSE_BETWEEN_EDITS_MS = 1000;

beforeEach(() => {
  vi.useFakeTimers();
});

function openSpec() {
  const { result } = renderHook(() => useSpecHistory());
  act(() => result.current.reset(testSpec()));
  const rename = (name: string) =>
    act(() => {
      result.current.edit((draft) => {
        draft.name = name;
      });
    });
  return { result, rename };
}

it("undoes and redoes edits", () => {
  const { result, rename } = openSpec();
  rename("run");
  vi.advanceTimersByTime(PAUSE_BETWEEN_EDITS_MS);
  rename("jump");
  act(() => result.current.undo());
  expect(result.current.spec?.name).toBe("run");
  act(() => result.current.undo());
  expect(result.current.spec?.name).toBe("walk");
  expect(result.current.steps).toEqual({ undo: 0, redo: 2 });
  act(() => result.current.redo());
  expect(result.current.spec?.name).toBe("run");
});

it("takes edits made close together as one step", () => {
  const { result, rename } = openSpec();
  rename("r");
  rename("ru");
  rename("run");
  act(() => result.current.undo());
  expect(result.current.spec?.name).toBe("walk");
});

it("forgets what was undone once there's a new edit", () => {
  const { result, rename } = openSpec();
  rename("run");
  act(() => result.current.undo());
  rename("jump");
  act(() => result.current.redo());
  expect(result.current.spec?.name).toBe("jump");
});
