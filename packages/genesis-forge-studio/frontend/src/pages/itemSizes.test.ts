import { expect, it } from "vitest";
import { sizeSegments, totalSize } from "./itemSizes";

it("adds up the sizes, if they're all known", () => {
  expect(totalSize({ velocity: 3, height: 1 })).toBe(4);
  expect(totalSize({ velocity: 3, height: null })).toBeNull();
});

it("says which values each observation fills, up to the first unknown size", () => {
  const spans = sizeSegments({ velocity: 3, height: 1, joints: null, action: 12 }).map(({ span }) => span);
  expect(spans).toEqual(["values 0–2", "value 3", "size unknown", "size unknown"]);
});
