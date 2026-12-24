import { expect, it } from "vitest";
import { countRefs, refTargets, renameRefs } from "./refs";
import { testSpec } from "./testSpec";

it("lists everything in the spec a $ref can point to", () => {
  const ids = refTargets(testSpec(), null).map((target) => target.id);
  expect(ids).toEqual(expect.arrayContaining(["robot", "sensors.imu", "objects.boxes", "actuators", "rewards"]));
});

it("counts and renames the references to a manager, and leaves the others alone", () => {
  const value = { a: { $ref: "x" }, b: [{ $ref: "x" }, { $ref: "y" }], c: "x" };
  expect(countRefs(value, "x")).toBe(2);
  expect(renameRefs(value, "x", "z")).toEqual({ a: { $ref: "z" }, b: [{ $ref: "z" }, { $ref: "y" }], c: "x" });
});
