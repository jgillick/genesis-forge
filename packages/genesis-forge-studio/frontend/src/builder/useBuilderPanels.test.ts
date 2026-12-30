import { act, renderHook } from "@testing-library/react";
import { beforeEach, expect, it } from "vitest";
import { useBuilderPanels } from "./useBuilderPanels";

const EXPERIMENT = "spec:walk";
const ROBOT = { kind: "part", part: "robot" } as const;
const HEIGHT = { kind: "manager", id: "rewards", item: "height" } as const;

beforeEach(() => {
  localStorage.clear();
  window.history.replaceState(null, "", "#");
});

it("opens a new spec on its robot, and later goes back to what was open", () => {
  const first = renderHook(() => useBuilderPanels(EXPERIMENT));
  expect(first.result.current.page).toEqual(ROBOT);
  act(() => first.result.current.select(HEIGHT));
  first.unmount();

  window.history.replaceState(null, "", "#");
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toEqual(HEIGHT);
  expect(renderHook(() => useBuilderPanels("spec:other")).result.current.page).toEqual(ROBOT);
});

it("keeps the panel closed once you've closed it", () => {
  const first = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => first.result.current.select(null));
  first.unmount();
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toBeNull();
});

it("keeps the page while you look at a link", () => {
  const { result } = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => result.current.select(HEIGHT));
  act(() => result.current.select({ kind: "link", name: "base" }));
  act(() => result.current.select({ kind: "link", name: "hip" }));
  expect(result.current.page).toEqual(HEIGHT);
  act(() => result.current.select(null));
  expect(result.current.selection).toEqual(HEIGHT);
  act(() => result.current.select(null));
  expect(result.current.page).toBeNull();
});

it("keeps the page when Back or a reload returns to a link", () => {
  const { result, unmount } = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => result.current.select(HEIGHT));
  window.history.replaceState(null, "", `#experiment=${encodeURIComponent(EXPERIMENT)}&item=link:base`);
  act(() => void window.dispatchEvent(new PopStateEvent("popstate")));
  expect(result.current.selection).toEqual({ kind: "link", name: "base" });
  expect(result.current.page).toEqual(HEIGHT);
  unmount();
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toEqual(HEIGHT);
});
