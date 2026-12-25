import { expect, it } from "vitest";
import { exampleLanes, timedEvents } from "./timelineLanes";

it("only takes events with an interval", () => {
  const items = {
    push: { interval_range_s: [4, 8], duration_range_s: 0.2 },
    shove: { duration_range_s: [0.1, 0.3] },
  };
  expect(timedEvents(items)).toEqual([{ key: "push", interval: [4, 8], duration: [0.2, 0.2] }]);
});

it("waits from the end of one event to the start of the next", () => {
  const [push] = exampleLanes([{ key: "push", interval: [4, 4], duration: [1, 1] }], 10, 1);
  expect(push.spans).toEqual([
    [4, 5],
    [9, 10],
  ]);
});

it("draws an event without a wait or a duration as happening every step", () => {
  const [drift] = exampleLanes([{ key: "drift", interval: [0, 0], duration: null }], 10, 1);
  expect(drift).toEqual({ key: "drift", spans: [[0, 10]], everyStep: true });
});

it("gives the same example for the same seed", () => {
  const events = timedEvents({ push: { interval_range_s: [1, 3] } });
  expect(exampleLanes(events, 20, 1)).toEqual(exampleLanes(events, 20, 1));
  expect(exampleLanes(events, 20, 1)).not.toEqual(exampleLanes(events, 20, 2));
});
