import { expect, it } from "vitest";
import { classNames, FUNCTION_KINDS, withNewFunction } from "./templates";

it("adds functions to a module, each with a name of its own", () => {
  const first = withNewFunction(null, FUNCTION_KINDS.reward);
  const second = withNewFunction(first.source, FUNCTION_KINDS.reward);
  expect(second.name).toBe("new_reward_2");
  expect(classNames(second.source)).toEqual(["new_reward", "new_reward_2"]);
  // The module's imports are only written once
  expect(second.source.match(/import torch/g)).toHaveLength(1);
});
