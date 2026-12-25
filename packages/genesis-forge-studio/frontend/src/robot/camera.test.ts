import { expect, it } from "vitest";
import { fovToShow } from "./camera";

it("keeps a camera's field of view when the view is at least as wide as its picture", () => {
  expect(fovToShow({ aspect: 1.5, fov: 40 }, 1.5)).toBeCloseTo(40, 6);
  expect(fovToShow({ aspect: 1.5, fov: 40 }, 2)).toBeCloseTo(40, 6);
});

it("widens the field of view when the view is narrower than the picture", () => {
  // Twice the height at 90 degrees is a half angle whose tangent is 2
  const doubled = (2 * Math.atan(2) * 180) / Math.PI;
  expect(fovToShow({ aspect: 2, fov: 90 }, 1)).toBeCloseTo(doubled, 6);
});
