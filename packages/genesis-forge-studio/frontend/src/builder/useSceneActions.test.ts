import { act, renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { SpecData } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { useSceneActions } from "./useSceneActions";

const registry = testRegistry({
  TerrainManager: { type: "terrain", kinds: ["TerrainManager"], doc: "", params: {} },
  EventManager: { type: "event", kinds: ["EventManager"], doc: "", params: {} },
});

/** Adds a manager to a spec whose terrain is a plane. */
function addToPlane(className: string) {
  const spec = testSpec();
  const edit = (change: (draft: SpecData) => void) => change(spec);
  const select = vi.fn();
  const { result } = renderHook(() => useSceneActions(testSpec(), registry, edit, select));
  act(() => result.current.addManager(className));
  return { spec, select, added: spec.managers[spec.managers.length - 1] };
}

it("turns a plane into a layout for a terrain manager, and opens the terrain's page", () => {
  const { spec, select, added } = addToPlane("TerrainManager");
  expect(added.class).toBe("TerrainManager");
  expect(spec.scene.terrain).toMatchObject({ type: "layout", grid: [[{ type: "Flat" }]] });
  expect(select).toHaveBeenCalledWith({ kind: "scene", part: "terrain" });
});

it("leaves the terrain alone for other managers, and opens them", () => {
  const { spec, select, added } = addToPlane("EventManager");
  expect(spec.scene.terrain).toEqual({ type: "plane" });
  expect(select).toHaveBeenCalledWith({ kind: "manager", id: added.id });
});
