import { expect, it } from "vitest";
import { countItemUses, countRefs, refTargets, renameItem, renameRefs, renameRewardNames } from "./refs";
import { testRegistry, testSpec } from "./testSpec";

it("lists everything in the spec a $ref can point to", () => {
  const ids = refTargets(testSpec(), null).map((target) => target.id);
  expect(ids).toEqual(expect.arrayContaining(["robot", "sensors.imu", "objects.boxes", "actuators", "rewards"]));
});

it("counts and renames the references to a manager, and leaves the others alone", () => {
  const value = { a: { $ref: "x" }, b: [{ $ref: "x" }, { $ref: "y" }], c: "x" };
  expect(countRefs(value, "x")).toBe(2);
  expect(renameRefs(value, "x", "z")).toEqual({ a: { $ref: "z" }, b: [{ $ref: "z" }, { $ref: "y" }], c: "x" });
});

it("lists a manager's functions and their methods", () => {
  const registry = testRegistry({});
  registry.functions["rewards.base_height"] = { category: "reward", doc: "", params: {}, methods: ["level"] };
  const targets = refTargets(testSpec(), registry).filter((target) => target.id.startsWith("rewards."));
  expect(targets).toEqual([
    { id: "rewards.cfg.height", kinds: ["MdpFn"], label: "rewards › height" },
    { id: "rewards.cfg.height.level", kinds: ["method"], label: "rewards › height › level" },
  ]);
});

it("renames the references to a manager's items with the manager", () => {
  const value = [{ $ref: "rewards" }, { $ref: "rewards.cfg.height" }, { $ref: "rewards_2.cfg.height" }];
  expect(countRefs(value, "rewards")).toBe(2);
  expect(renameRefs(value, "rewards", "goals")).toEqual([
    { $ref: "goals" },
    { $ref: "goals.cfg.height" },
    { $ref: "rewards_2.cfg.height" },
  ]);
});

it("renames a reward where the curriculum names it, and nowhere else", () => {
  const registry = testRegistry({});
  registry.functions["curriculum.reward_weight"] = { category: "curriculum", doc: "", params: {} };
  registry.functions["curriculum.reward_below"] = { category: "condition", doc: "", params: {} };
  registry.functions["my_events.cheer"] = { category: "event", doc: "", params: {} };
  const itemFor = (reward: string) => ({
    when: { $fn: "curriculum.reward_below", args: { reward } },
    fn: { $fn: "curriculum.reward_weight", args: { reward, increment: 1 } },
  });
  const other = { fn: { $fn: "my_events.cheer", args: { reward: "height" } } };
  const managersWith = (reward: string) => [
    { id: "curriculum", class: "CurriculumManager", args: { cfg: { ramp: itemFor(reward), other } } },
  ];
  expect(renameRewardNames(managersWith("height"), registry, "height", "tall")).toEqual(managersWith("tall"));
});

it("counts what uses an item, and renames it everywhere", () => {
  const registry = testRegistry({
    RewardManager: { type: "reward", kinds: [], doc: "", params: {} },
    CurriculumManager: { type: "curriculum", kinds: [], doc: "", params: {} },
  });
  registry.functions["curriculum.reward_weight"] = { category: "curriculum", doc: "", params: {} };
  const managersWith = (reward: string) => [
    { id: "rewards", class: "RewardManager", args: { cfg: { [reward]: { fn: { $fn: "rewards.base_height" } } } } },
    {
      id: "curriculum",
      class: "CurriculumManager",
      args: {
        cfg: {
          ramp: { fn: { $fn: "curriculum.reward_weight", args: { reward } } },
          // An item of another manager with the reward's name
          height: { fn: { $fn: "curriculum.fn_param", args: { target: { $ref: `rewards.cfg.${reward}` } } } },
        },
      },
    },
  ];
  const managers = managersWith("height");
  const reward = { managerId: "rewards", param: "cfg", name: "height" };
  expect(countItemUses(managers, registry, reward)).toBe(2);
  expect(renameItem(managers, registry, reward, "tall")).toEqual(managersWith("tall"));

  const other = { managerId: "curriculum", param: "cfg", name: "height" };
  expect(countItemUses(managers, registry, other)).toBe(0);
  const renamed = renameItem(managers, registry, other, "taller");
  expect(renamed[0]).toEqual(managers[0]);
  expect(Object.keys(renamed[1].args.cfg as object)).toEqual(["ramp", "taller"]);
});
