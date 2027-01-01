import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import { BuilderContext } from "../builder/BuilderContext";
import type { BuilderContextValue } from "../builder/BuilderContext";
import type { ManagerData, SpecData } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { TerrainSettings } from "./TerrainSettings";

const pair = { type: "array" as const, items: { type: "number" as const } };
const registry = {
  ...testRegistry({
    TerrainManager: {
      type: "terrain",
      kinds: ["TerrainManager"],
      doc: "",
      params: { layout: { required: false, schema: { "x-ref": ["TerrainLayout"] }, default: null } },
    },
  }),
  terrain_layout: {
    doc: "",
    params: {
      subterrain_size: { required: false, schema: pair, default: [12, 12] },
      pos: { required: false, schema: pair, default: [0, 0, 0] },
    },
  },
};
const FLAT = { type: "Flat" };
const TERRAIN_PAGE = { kind: "scene", part: "terrain" };

/** Shows the page for a spec with this terrain and terrain manager. Returns the spec as it is now. */
function openPage(terrain: SpecData["scene"]["terrain"], managerArgs?: ManagerData["args"]) {
  const spec = testSpec();
  spec.scene.terrain = terrain;
  if (managerArgs) spec.managers = [{ id: "ground", class: "TerrainManager", args: managerArgs }];
  const select = vi.fn();
  let current = spec;

  function Page() {
    const [shown, setShown] = useState(spec);
    current = shown;
    const edit = (change: (draft: SpecData) => void) => {
      const draft = structuredClone(shown);
      change(draft);
      setShown(draft);
    };
    const builder = { spec: shown, registry, edit, select } as unknown as BuilderContextValue;
    return (
      <BuilderContext.Provider value={builder}>
        <TerrainSettings />
      </BuilderContext.Provider>
    );
  }
  render(<Page />);
  return { select, specNow: () => current };
}

const usesLayout = { layout: { $ref: "terrain_layout" } };

it("stays on the page when its terrain manager is removed or renamed", () => {
  const { select, specNow } = openPage({ type: "layout", grid: [[FLAT]] }, usesLayout);
  const id = screen.getByDisplayValue("ground");
  fireEvent.change(id, { target: { value: "hills" } });
  fireEvent.blur(id);
  expect(specNow().managers[0].id).toBe("hills");
  expect(select).toHaveBeenLastCalledWith(TERRAIN_PAGE);

  select.mockClear();
  fireEvent.click(screen.getByRole("button", { name: "Remove hills" }));
  expect(specNow().managers).toEqual([]);
  expect(select).toHaveBeenLastCalledWith(TERRAIN_PAGE);
});

it("keeps the terrain under the robot when its size goes back to the default", () => {
  const options = { subterrain_size: [50, 50], pos: [-25, -25, 0] };
  const { specNow } = openPage({ type: "layout", grid: [[FLAT]], options });
  fireEvent.click(screen.getByRole("button", { name: "Set Subterrain size back to the default" }));
  expect(specNow().scene.terrain.options).toEqual({ pos: [-6, -6, 0] });
});

it("adds a row as long as the others", () => {
  const { specNow } = openPage({ type: "layout", grid: [[{ type: "Wave" }, FLAT]] });
  fireEvent.click(screen.getByRole("button", { name: "+ Add a row" }));
  expect(specNow().scene.terrain.grid).toEqual([
    [{ type: "Wave" }, FLAT],
    [FLAT, FLAT],
  ]);
});

it("turns a plane into a layout when the terrain is edited", () => {
  const { specNow } = openPage({ type: "plane" });
  fireEvent.click(screen.getByRole("button", { name: "Add a subterrain to row 1" }));
  expect(specNow().scene.terrain).toMatchObject({ type: "layout", grid: [[FLAT, FLAT]] });
});

it("turns a plane into a layout when a terrain manager is pointed to it", () => {
  const { specNow } = openPage({ type: "plane" }, { layout: { $ref: "" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Layout" }), { target: { value: "terrain_layout" } });
  expect(specNow().managers[0].args).toEqual(usesLayout);
  expect(specNow().scene.terrain).toMatchObject({ type: "layout", grid: [[FLAT]] });
});
