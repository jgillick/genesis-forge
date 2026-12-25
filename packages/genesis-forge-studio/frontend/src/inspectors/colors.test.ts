import { expect, it } from "vitest";
import { fromHex, toHex } from "./colors";

it("converts a color to hex and back, and keeps its alpha", () => {
  expect(toHex([1, 0.2, 0, 0.5])).toBe("#ff3300");
  expect(fromHex("#ff3300", 0.5)).toEqual([1, 0.2, 0, 0.5]);
});

it("clamps channels that are out of range", () => {
  expect(toHex([2, -1, 0])).toBe("#ff0000");
});
