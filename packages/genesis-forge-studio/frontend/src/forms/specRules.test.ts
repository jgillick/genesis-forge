// The rules for a spec that the forms have a copy of. The server's test_spec_rules.py checks the same
// file against the server's own rules.
import { expect, it } from "vitest";
import rules from "../../../tests/spec_rules.json";
import { wandbProject } from "../inspectors/wandbConfig";
import type { FunctionInfo, ManagerData, Schema } from "../shared/api";
import { itemEntries } from "../shared/managers";
import { testRegistry } from "../shared/testSpec";
import { paramsInSpec } from "./paramsInSpec";

const managers = rules.managers as unknown as ManagerData[];
const functions = rules.functions as unknown as Record<string, FunctionInfo>;
const registry = testRegistry({
  RewardManager: { type: "reward", kinds: ["RewardManager"], doc: "", params: {} },
  VelocityCommandManager: { type: "command", kinds: ["CommandManager"], doc: "", params: {} },
});
registry.functions = functions;

const paramsOf = (fn: string, args: Record<string, unknown>) => paramsInSpec(functions[fn], args, managers, registry);

it("names the items' functions like the server", () => {
  expect(managers.flatMap(itemEntries).map(({ ref }) => ref)).toEqual(rules.item_refs);
});

it.each(rules.choices)("offers $fn the choices for $param that the server accepts", ({ fn, args, param, choices }) => {
  const offered = paramsOf(fn, args)[param].schema.enum ?? [];
  expect([...offered].sort()).toEqual(choices);
});

it("offers the names of a command's range", () => {
  const { fn, args, names } = rules.range_names;
  const variants = paramsOf(fn, args).iterations.schema.anyOf ?? [];
  const values = variants[0].additionalProperties as Schema;
  const properties = values.anyOf?.[0].properties ?? {};
  expect(Object.keys(properties).sort()).toEqual(names);
});

it.each(rules.left_out)("leaves out what doesn't go with $set", ({ set, value, left_out }) => {
  const shown = Object.keys(paramsOf("curriculum.reward_weight", { [set]: value }));
  expect(shown).toContain(set);
  for (const name of left_out) expect(shown).not.toContain(name);
});

it.each(rules.wandb)("knows whether $cfg logs to wandb", ({ cfg, logs }) => {
  expect(wandbProject(cfg) !== undefined).toBe(logs);
});
