import { expect, it } from "vitest";
import type { Schema } from "./api";
import { defaultFor, fitsCategory, matches } from "./schemas";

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

it("starts with a manager's condition only when the spec has one", () => {
  const when: Schema = { anyOf: [{ "x-ref": ["condition"] }, { "x-fn": "any" }] };
  const condition = { id: "velocity.when_moving", kinds: ["condition"] };
  expect(defaultFor(when, null, [condition])).toEqual({ $ref: "velocity.when_moving" });
  expect(defaultFor(when, null, [{ id: "robot", kinds: ["RigidEntity"] }])).toEqual({ $fn: "" });
});

it("offers your own functions wherever a reward, observation or termination goes, but not for events", () => {
  expect(fitsCategory("any", "reward")).toBe(true);
  expect(fitsCategory("any", "event")).toBe(false);
  // An event that lasts needs the interval mode's timer
  expect(fitsCategory("duration_event", "event")).toBe(true);
  expect(fitsCategory("duration_event", "reset")).toBe(false);
});
