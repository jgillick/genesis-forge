import { expect, it, vi } from "vitest";
import { testRegistry, testSpec } from "../shared/testSpec";
import { confirmRemoval } from "./confirmRemoval";

const height = { managerId: "rewards", param: "cfg", name: "height" };

it("asks only when something else uses the item", () => {
  const ask = vi.spyOn(window, "confirm").mockReturnValue(false);
  const { managers } = testSpec();
  expect(confirmRemoval(managers, testRegistry({}), height)).toBe(true);
  expect(ask).not.toHaveBeenCalled();

  const target = { $ref: "rewards.cfg.height" };
  const curriculum = {
    id: "curriculum",
    class: "CurriculumManager",
    args: { cfg: { taller: { fn: { $fn: "curriculum.fn_param", args: { target } } } } },
  };
  expect(confirmRemoval([...managers, curriculum], testRegistry({}), height)).toBe(false);
  expect(ask).toHaveBeenCalledOnce();
});
