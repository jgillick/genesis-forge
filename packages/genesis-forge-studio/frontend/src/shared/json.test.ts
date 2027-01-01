import { expect, it } from "vitest";
import { renameKey } from "./json";

it("renames a key without moving it", () => {
  const renamed = renameKey({ height: 1, speed: 2, energy: 3 }, "speed", "velocity");
  expect(Object.entries(renamed)).toEqual([
    ["height", 1],
    ["velocity", 2],
    ["energy", 3],
  ]);
});
