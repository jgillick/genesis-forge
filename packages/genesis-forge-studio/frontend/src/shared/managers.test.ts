import { expect, it } from "vitest";
import { itemParam } from "./managers";
import { testSpec } from "./testSpec";

it("finds which argument holds an item", () => {
  const rewards = testSpec().managers[2];
  expect(itemParam(rewards, "height")).toBe("cfg");
  expect(itemParam(rewards, "nope")).toBeUndefined();
});
