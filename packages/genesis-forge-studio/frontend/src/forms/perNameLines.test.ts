import { expect, it } from "vitest";
import { perNameLines } from "./perNameLines";

/** The value after one change */
function changed(value: unknown, change: (lines: ReturnType<typeof perNameLines>) => void): unknown {
  let result = value;
  change(perNameLines("number", value, (newValue) => (result = newValue)));
  return result;
}

it("turns one value into a dict when a line is added", () => {
  expect(changed(20, (lines) => lines.setLine(0, 30))).toBe(30);
  expect(changed(20, (lines) => lines.add(".*_hip"))).toEqual({ ".*": 20, ".*_hip": 20 });
});

it("refuses a name that another line has", () => {
  const lines = perNameLines("number", { hip: 1, knee: 2 }, () => {});
  expect(lines.rename("hip", "knee")).toMatch("already here");
  expect(changed({ hip: 1, knee: 2 }, (current) => current.rename("hip", "thigh"))).toEqual({ thigh: 1, knee: 2 });
});
