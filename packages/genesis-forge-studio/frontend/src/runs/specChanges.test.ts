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

/** The test spec with observations and reset events, in the order you give them. */
function specWithOrder(observations: string[], events: string[], rewards: string[] = []) {
  const items = (names: string[]) => Object.fromEntries(names.map((name) => [name, { fn: { $fn: name } }]));
  const spec = testSpec();
  spec.managers.push(
    { id: "observations", class: "ObservationManager", args: { cfg: items(observations) } },
    { id: "events", class: "EventManager", args: { on_reset: items(events) } },
    { id: "more_rewards", class: "RewardManager", args: { cfg: items(rewards) } },
  );
  return spec;
}

it("says when observations or events are in another order", () => {
  const before = specWithOrder(["imu", "joints", "command"], ["pose", "push"]);
  const after = specWithOrder(["joints", "imu", "command"], ["push", "pose"]);
  expect(specChanges(before, after)).toEqual([
    {
      group: "Observations",
      setting: "order",
      before: ["imu", "joints", "command"],
      after: ["joints", "imu", "command"],
    },
    { group: "Events", setting: "on_reset › order", before: ["pose", "push"], after: ["push", "pose"] },
  ]);
});

it("doesn't count another order when it's only from an added observation", () => {
  const before = specWithOrder(["imu", "joints"], []);
  const after = specWithOrder(["command", "imu", "joints"], []);
  expect(specChanges(before, after).map(({ setting }) => setting)).toEqual(["command"]);
});

it("doesn't count the order of rewards, which is only for reading", () => {
  const before = specWithOrder([], [], ["height", "speed"]);
  const after = specWithOrder([], [], ["speed", "height"]);
  expect(specChanges(before, after)).toEqual([]);
});
