import { act, renderHook } from "@testing-library/react";
import { beforeEach, expect, it } from "vitest";
import { useBuilderPanels } from "./useBuilderPanels";

const EXPERIMENT = "spec:walk";
const ROBOT = { kind: "part", part: "robot" } as const;
const HEIGHT = { kind: "manager", id: "rewards", item: "height" } as const;

beforeEach(() => {
  window.history.replaceState(null, "", "#");
});

it("opens every spec on its robot, whatever you had open in it before", () => {
  const first = renderHook(() => useBuilderPanels(EXPERIMENT));
  expect(first.result.current.page).toEqual(ROBOT);
  act(() => first.result.current.select(HEIGHT));
  first.unmount();

  window.history.replaceState(null, "", "#experiment=spec%3Aother");
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toEqual(ROBOT);
});

it("opens what was open again after a reload", () => {
  window.history.replaceState(null, "", `#experiment=${encodeURIComponent(EXPERIMENT)}`);
  const first = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => first.result.current.select(HEIGHT));
  first.unmount();
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toEqual(HEIGHT);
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

it("keeps the page when Back returns to a link", () => {
  const { result } = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => result.current.select(HEIGHT));
  window.history.replaceState(null, "", `#experiment=${encodeURIComponent(EXPERIMENT)}&item=link:base`);
  act(() => void window.dispatchEvent(new PopStateEvent("popstate")));
  expect(result.current.selection).toEqual({ kind: "link", name: "base" });
  expect(result.current.page).toEqual(HEIGHT);
});

it("keeps the panel closed after a reload", () => {
  window.history.replaceState(null, "", `#experiment=${encodeURIComponent(EXPERIMENT)}`);
  const first = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => first.result.current.select(null));
  first.unmount();
  expect(renderHook(() => useBuilderPanels(EXPERIMENT)).result.current.page).toBeNull();
});

it("opens the robot when Back returns to a URL from before anything was open", () => {
  const { result } = renderHook(() => useBuilderPanels(EXPERIMENT));
  act(() => result.current.select(HEIGHT));
  window.history.replaceState(null, "", `#experiment=${encodeURIComponent(EXPERIMENT)}`);
  act(() => void window.dispatchEvent(new PopStateEvent("popstate")));
  expect(result.current.page).toEqual(ROBOT);
});
