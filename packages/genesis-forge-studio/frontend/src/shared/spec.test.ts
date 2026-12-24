import { describe, expect, it } from "vitest";
import type { Schema } from "./api";
import {
  aboutOf,
  countRefs,
  defaultFor,
  fitsCategory,
  fullMatch,
  groupPatterns,
  humanize,
  itemParam,
  managerIdProblem,
  matches,
  nameMatches,
  newManagerId,
  objectsLabel,
  refTargets,
  renameKey,
  renameRefs,
} from "./spec";
import { testSpec } from "./testSpec";

describe("references", () => {
  it("lists everything in the spec a $ref can point to", () => {
    const ids = refTargets(testSpec(), null).map((target) => target.id);
    expect(ids).toEqual(expect.arrayContaining(["robot", "sensors.imu", "objects.boxes", "actuators", "rewards"]));
  });

  it("counts and renames the references to a manager, and leaves the others alone", () => {
    const value = { a: { $ref: "x" }, b: [{ $ref: "x" }, { $ref: "y" }], c: "x" };
    expect(countRefs(value, "x")).toBe(2);
    expect(renameRefs(value, "x", "z")).toEqual({ a: { $ref: "z" }, b: [{ $ref: "z" }, { $ref: "y" }], c: "x" });
  });
});

describe("names", () => {
  it("renames a key without moving it", () => {
    const renamed = renameKey({ height: 1, speed: 2, energy: 3 }, "speed", "velocity");
    expect(Object.entries(renamed)).toEqual([
      ["height", 1],
      ["velocity", 2],
      ["energy", 3],
    ]);
  });

  it("refuses an id that's taken, means part of the scene, or isn't a Python name", () => {
    expect(managerIdProblem("rewards", ["rewards"])).toMatch("already taken");
    expect(managerIdProblem("robot", [])).toMatch("part of the scene");
    expect(managerIdProblem("2nd", [])).toMatch("start with a digit");
    expect(managerIdProblem("second", ["rewards"])).toBeNull();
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
});

describe("schemas", () => {
  const optionalNumber: Schema = { anyOf: [{ type: "number" }, { type: "null" }] };
  const pair: Schema = { type: "array", prefixItems: [{ type: "number" }, { type: "number" }] };

  it("tells which values a schema describes", () => {
    expect(matches(optionalNumber, null)).toBe(true);
    expect(matches(optionalNumber, "1")).toBe(false);
    expect(matches(pair, [1, 2])).toBe(true);
    expect(matches(pair, [1])).toBe(false);
    // A tagged value is an object in JSON, but isn't a plain one
    expect(matches({ type: "object" }, { $ref: "robot" })).toBe(false);
  });

  it("makes a value to start from, which isn't none when there's a choice", () => {
    expect(defaultFor(optionalNumber, null, [])).toBe(0);
    expect(defaultFor(pair, null, [])).toEqual([0, 0]);
  });

  it("offers your own functions wherever a reward, observation or termination goes, but not for events", () => {
    expect(fitsCategory("any", "reward")).toBe(true);
    expect(fitsCategory("any", "event")).toBe(false);
    // An event that lasts needs the interval mode's timer
    expect(fitsCategory("duration_event", "event")).toBe(true);
    expect(fitsCategory("duration_event", "reset")).toBe(false);
  });
});

describe("words", () => {
  it("writes an argument's name as a label", () => {
    expect(humanize("max_episode_length_sec")).toBe("Max episode length (s)");
    expect(humanize("decimate_face_num")).toBe("Decimate face count");
    expect(humanize("s")).toBe("S");
  });

  it("takes the first sentence of a docstring, without its markup", () => {
    expect(aboutOf("Moves the :class:`~a.Robot` up. Then down.\n\nMore.")).toBe("Moves the a.Robot up");
    expect(aboutOf(undefined)).toBe("");
  });

  it("counts a group of objects", () => {
    expect(objectsLabel({ shape: "Box", count: 30 })).toBe("30 Boxes");
    expect(objectsLabel({ shape: "Sphere" })).toBe("a Sphere");
  });
});

it("finds which argument holds an item", () => {
  const rewards = testSpec().managers[2];
  expect(itemParam(rewards, "height")).toBe("cfg");
  expect(itemParam(rewards, "nope")).toBeUndefined();
});
