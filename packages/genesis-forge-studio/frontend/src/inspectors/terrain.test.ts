import { expect, it } from "vitest";
import { testSpec } from "../shared/testSpec";
import { keepCentered, layoutOfTerrain } from "./terrain";

const DEFAULTS = { subterrain_size: [12, 12], pos: [0, 0, 0] };

it("shows a plane as flat ground centered on the origin", () => {
  const layout = layoutOfTerrain(testSpec().scene);
  expect(layout.grid).toEqual([[{ type: "Flat" }]]);
  const { subterrain_size: size, pos } = layout.options as Record<string, number[]>;
  expect(pos).toEqual([-size[0] / 2, -size[1] / 2, 0]);
});

it("keeps a layout as it is", () => {
  const terrain = {
    type: "layout" as const,
    grid: [[{ type: "Wave" }], [{ type: "Flat", level: 1 }]],
    options: { seed: 3 },
  };
  expect(layoutOfTerrain({ ...testSpec().scene, terrain })).toEqual(terrain);
});

it("keeps a centered terrain centered when its size changes", () => {
  const before = { subterrain_size: [50, 50], pos: [-25, -25, 1] };
  expect(keepCentered(before, { ...before, subterrain_size: [12, 20] }, DEFAULTS).pos).toEqual([-6, -10, 1]);
});

it("leaves a terrain you've placed yourself where it is", () => {
  const placed = { subterrain_size: [50, 50], pos: [0, 0, 0] };
  expect(keepCentered(placed, { ...placed, subterrain_size: [12, 12] }, DEFAULTS).pos).toEqual([0, 0, 0]);
  const centered = { subterrain_size: [50, 50], pos: [-25, -25, 0] };
  expect(keepCentered(centered, { ...centered, pos: [1, 2, 0] }, DEFAULTS).pos).toEqual([1, 2, 0]);
});

it("uses the default for an option that isn't set", () => {
  const centered = { subterrain_size: [50, 50], pos: [-25, -25, 0] };
  expect(keepCentered(centered, { pos: centered.pos }, DEFAULTS)).toEqual({ pos: [-6, -6, 0] });
  const withoutPos = { subterrain_size: [50, 50] };
  expect(keepCentered(centered, withoutPos, DEFAULTS)).toEqual(withoutPos);
});
