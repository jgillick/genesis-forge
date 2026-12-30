import { expect, it } from "vitest";
import { testSpec } from "../shared/testSpec";
import { specChanges } from "./specChanges";

it("finds nothing between equal specs", () => {
  expect(specChanges(testSpec(), testSpec())).toEqual([]);
});

it("says where a value changed", () => {
  const after = testSpec();
  after.managers[2].args.cfg = { height: { weight: -2, fn: { $fn: "rewards.base_height" } } };
  expect(specChanges(testSpec(), after)).toEqual([
    { group: "Rewards", setting: "height › weight", before: -1, after: -2 },
  ]);
});

it("doesn't count managers that only moved in the list", () => {
  const after = testSpec();
  const added = { id: "power", class: "PowerMonitor", args: {} };
  after.managers.unshift(added);
  expect(specChanges(testSpec(), after)).toEqual([
    { group: "Power", setting: "PowerMonitor", before: undefined, after: added },
  ]);
});
