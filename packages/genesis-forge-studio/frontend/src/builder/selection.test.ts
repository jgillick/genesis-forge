import { afterEach, describe, expect, it } from "vitest";
import type { Selection } from "./selection";
import { selectionFor, selectionForRef, selectionFromHash, selectionHashItem } from "./selection";
import { testSpec } from "../shared/testSpec";

const openHash = (item: string, experiment = "spec:a") =>
  window.history.replaceState(null, "", `#${new URLSearchParams({ experiment, item })}`);

afterEach(() => window.history.replaceState(null, "", "#"));

describe("the selection in the URL", () => {
  it.each<Selection>([
    { kind: "manager", id: "rewards" },
    { kind: "manager", id: "rewards", item: "height" },
    { kind: "link", name: "base" },
    { kind: "scene", part: "terrain" },
    { kind: "part", part: "rewards" },
    null,
  ])("opens again as it was: %o", (selection) => {
    openHash(selectionHashItem(selection));
    expect(selectionFromHash("spec:a")).toEqual(selection);
  });

  it("ignores another experiment's, and parts that don't exist", () => {
    openHash("link:base", "spec:b");
    expect(selectionFromHash("spec:a")).toBeUndefined();
    openHash("scene:nope");
    expect(selectionFromHash("spec:a")).toBeUndefined();
  });
});

it("opens what a problem is about", () => {
  const spec = testSpec();
  const height = { kind: "manager", id: "rewards", item: "height" };
  expect(selectionFor("managers[2] (rewards).cfg.height.fn", spec)).toEqual(height);
  expect(selectionFor("managers[0] (actuators).kp", spec)).toEqual({ kind: "manager", id: "actuators" });
  expect(selectionFor("scene.sensors.imu.link", spec)).toEqual({ kind: "sensor", name: "imu" });
  expect(selectionFor("training.cfg", spec)).toEqual({ kind: "scene", part: "runner" });
  expect(selectionFor("env.dt", spec)).toEqual({ kind: "scene", part: "env" });
  expect(selectionFor("scene.sim.substeps", spec)).toEqual({ kind: "scene", part: "simulation" });
});

it("opens what a $ref points to", () => {
  const spec = testSpec();
  expect(selectionForRef("terrain_layout", spec)).toEqual({ kind: "scene", part: "terrain" });
  expect(selectionForRef("sensors.imu", spec)).toEqual({ kind: "sensor", name: "imu" });
  expect(selectionForRef("objects.boxes", spec)).toEqual({ kind: "object", name: "boxes" });
  expect(selectionForRef("actuators", spec)).toEqual({ kind: "manager", id: "actuators" });
  expect(selectionForRef("actuators.when_stopped", spec)).toEqual({ kind: "manager", id: "actuators" });
  const height = { kind: "manager", id: "rewards", item: "height" };
  expect(selectionForRef("rewards.cfg.height", spec)).toEqual(height);
  expect(selectionForRef("rewards.cfg.height.method", spec)).toEqual(height);
});
