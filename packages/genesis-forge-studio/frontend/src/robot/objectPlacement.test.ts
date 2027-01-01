import { expect, it } from "vitest";
import type { ObjectData } from "../shared/api";
import { testRegistry } from "../shared/testSpec";
import { objectStarts } from "./objectPlacement";

/** Where the objects start, with the defaults for what `object` leaves out. */
const startsOf = (object: ObjectData) => objectStarts({ ...testRegistry({}).defaults.object, ...object });

it("rests an object without a position on the ground, a metre ahead", () => {
  expect(startsOf({ shape: "Box", size: [0.2, 0.2, 0.6] })).toEqual([[1, 0, 0.3]]);
  expect(startsOf({ shape: "Sphere" })).toEqual([[1, 0, 0.05]]);
  expect(startsOf({ shape: "Cylinder", height: 0.4 })).toEqual([[1, 0, 0.2]]);
});

it("starts the objects of a group in a row", () => {
  const starts = startsOf({ shape: "Sphere", radius: 0.3, count: 3, pos: [0, 2, 1] });
  expect(starts).toEqual([
    [0, 2, 1],
    [1, 2, 1],
    [2, 2, 1],
  ]);
});
