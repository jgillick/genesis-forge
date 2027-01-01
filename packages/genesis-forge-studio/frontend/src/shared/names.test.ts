import { expect, it } from "vitest";
import { fullMatch, groupPatterns, itemNameProblem, managerIdProblem, nameMatches, newManagerId } from "./names";

it("refuses an id that's taken, means part of the scene, or isn't a Python name", () => {
  expect(managerIdProblem("rewards", ["rewards"])).toMatch("already taken");
  expect(managerIdProblem("robot", [])).toMatch("part of the scene");
  expect(managerIdProblem("2nd", [])).toMatch("start with a digit");
  expect(managerIdProblem("second", ["rewards"])).toBeNull();
});

it("refuses an item's name that a $ref couldn't use", () => {
  expect(itemNameProblem("push.harder", [])).toMatch("dot");
  expect(itemNameProblem("push", ["push"])).toMatch("already taken");
  expect(itemNameProblem("push harder", ["push"])).toBeNull();
});

it("names a new manager after its class, with a number once that's taken", () => {
  expect(newManagerId("RewardManager", [])).toBe("reward_manager");
  expect(newManagerId("RewardManager", ["reward_manager"])).toBe("reward_manager_2");
});

it("matches a pattern against the whole name, as the server does", () => {
  expect(fullMatch(".*_hip", "FL_hip")).toBe(true);
  expect(fullMatch("hip", "FL_hip")).toBe(false);
  expect(fullMatch("(", "(")).toBe(false);
  // The exact name counts even when it isn't a pattern
  expect(nameMatches("(", "(")).toBe(true);
});

it("finds the patterns that match a group of names, but not all of them", () => {
  const patterns = groupPatterns(["FL_hip", "FR_hip", "FL_knee", "FR_knee"]);
  expect(patterns).toEqual([
    { pattern: ".*_hip", count: 2 },
    { pattern: ".*_knee", count: 2 },
    { pattern: "FL_.*", count: 2 },
    { pattern: "FR_.*", count: 2 },
  ]);
});
