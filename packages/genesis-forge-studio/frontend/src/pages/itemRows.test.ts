import { expect, it } from "vitest";
import type { Schema } from "../shared/api";
import { itemColumns, rowGroups } from "./itemRows";

const observation: Schema = {
  properties: { fn: { "x-fn": "observation" }, scale: {}, noise: {}, clip: {}, delay: {} },
};
const termination: Schema = { properties: { fn: { "x-fn": "termination" }, time_out: {} } };

it("gives a column to the first settings that an item sets", () => {
  const items = { height: { fn: {}, noise: 0.1, delay: 1 }, velocity: { fn: {}, scale: 2, clip: [-1, 1] } };
  expect(itemColumns(observation, items).settings).toEqual(["scale", "noise", "clip"]);
  expect(itemColumns(observation, { height: { fn: {} } }).settings).toEqual([]);
});

it("separates timeouts from failures", () => {
  const items = { timeout: { time_out: true }, fell: {}, tilted: { time_out: false } };
  const groups = rowGroups(termination, items).map(({ title, names }) => [title, names]);
  expect(groups).toEqual([
    ["Failures", ["fell", "tilted"]],
    ["Timeouts", ["timeout"]],
  ]);
});

it("has one group for other items, named for what it adds", () => {
  const [group, ...others] = rowGroups(observation, { height: {} });
  expect(others).toEqual([]);
  expect(group).toEqual({ title: null, adds: "an observation", names: ["height"], extra: {} });
});
