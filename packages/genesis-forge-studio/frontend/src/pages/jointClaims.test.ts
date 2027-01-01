import { expect, it } from "vitest";
import { claimFor, withoutOwnValue, withOwnValue, withSharedValue } from "./jointClaims";

it("gives a joint the value of the first pattern that matches", () => {
  const setting = { ".*_hip": 0.1, ".*": 0.5 };
  expect(claimFor(setting, "FL_hip")).toEqual({ pattern: ".*_hip", value: 0.1 });
  expect(claimFor(setting, "FL_calf")).toEqual({ pattern: ".*", value: 0.5 });
  expect(claimFor({ ".*_hip": 0.1 }, "FL_calf")).toBeNull();
});

it("treats one value as every joint's", () => {
  const claim = { pattern: null, value: 20 };
  expect(claimFor(20, "FL_hip")).toEqual(claim);
  expect(withSharedValue(20, claim, 25)).toBe(25);
});

it("changes a shared value for every joint of its pattern", () => {
  const claim = { pattern: ".*", value: 0.5 };
  expect(withSharedValue({ FL_hip: 0.1, ".*": 0.5 }, claim, 0.6)).toEqual({ FL_hip: 0.1, ".*": 0.6 });
});

it("puts a joint's own value before the patterns, and takes it away again", () => {
  const own = withOwnValue(20, "FL_hip", 30);
  expect(Object.entries(own)).toEqual([
    ["FL_hip", 30],
    [".*", 20],
  ]);
  expect(withoutOwnValue(own, "FL_hip")).toBe(20);
  expect(withoutOwnValue({ FL_hip: 30 }, "FL_hip")).toBeUndefined();
});
