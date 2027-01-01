import { describe, expect, it } from "vitest";
import type { FunctionInfo, ManagerData, Schema } from "../shared/api";
import { testRegistry, testSpec } from "../shared/testSpec";
import { paramsInSpec } from "./paramsInSpec";

const number: Schema = { type: "number" };
const range: Schema = { type: "array", prefixItems: [number, number] };
const none: Schema = { type: "null" };
const iterationsOf = (values: Schema): Schema => ({
  anyOf: [{ type: "object", additionalProperties: values, propertyNames: { pattern: "^\\d+$" } }, none],
});
const optional = (schema: Schema) => ({ required: false, schema });
const required = (schema: Schema) => ({ required: true, schema });

const curriculumFunction = (params: FunctionInfo["params"]): FunctionInfo => ({
  category: "curriculum",
  doc: "",
  params,
});
const schedule = {
  iterations: optional(iterationsOf({})),
  increment: optional({ anyOf: [number, none] }),
  limit: optional({ anyOf: [number, none] }),
};

const registry = testRegistry({
  RewardManager: { type: "reward", kinds: ["RewardManager"], doc: "", params: {} },
});
registry.functions["rewards.base_height"] = {
  category: "reward",
  doc: "",
  params: { target_height: optional(number), old: { ...optional(number), deprecated: true } },
};

describe("the settings of a curriculum function", () => {
  it("offers the spec's rewards by name", () => {
    const info = curriculumFunction({ reward: required({ type: "string" }) });
    const { reward } = paramsInSpec(info, {}, testSpec().managers, registry);
    expect(reward.schema).toEqual({ enum: ["height"] });
  });

  it("offers the target's settings, and its values take the picked one's type", () => {
    const info = curriculumFunction({
      ...schedule,
      target: required({ "x-ref": ["MdpFn"] }),
      param: required({ type: "string" }),
    });
    const args = { target: { $ref: "rewards.cfg.height" }, param: "target_height" };
    const params = paramsInSpec(info, args, testSpec().managers, registry);
    expect(params.param.schema).toEqual({ enum: ["target_height"] });
    expect(params.iterations.schema).toEqual(iterationsOf(number));
  });

  it("gives a command's values a field for each part of its range", () => {
    const byName: Schema = { anyOf: [range, { type: "object", additionalProperties: range }] };
    const info = curriculumFunction({
      iterations: optional(iterationsOf(byName)),
      command: required({ "x-ref": ["CommandManager"] }),
    });
    const valuesFor = (commandRange: unknown) => {
      const command: ManagerData = { id: "velocity", class: "VelocityCommandManager", args: { range: commandRange } };
      return paramsInSpec(info, { command: { $ref: "velocity" } }, [command], registry).iterations.schema;
    };
    const named: Schema = { type: "object", properties: { lin_vel_x: range } };
    expect(valuesFor({ lin_vel_x: [-1, 1] })).toEqual(iterationsOf({ anyOf: [named] }));
    expect(valuesFor([-1, 1])).toEqual(iterationsOf({ anyOf: [range] }));
  });

  it.each([
    [{}, ["reward", "iterations", "increment"]],
    [{ iterations: {} }, ["reward", "iterations"]],
    [{ increment: 1 }, ["reward", "increment", "limit"]],
    // A setting that's set stays, so you can remove it
    [{ iterations: {}, limit: 1 }, ["reward", "iterations", "limit"]],
  ])("shows the settings that go with %o", (args, names) => {
    const info = curriculumFunction({ ...schedule, reward: required({ type: "string" }) });
    expect(Object.keys(paramsInSpec(info, args, testSpec().managers, registry))).toEqual(names);
  });
});

it("leaves other functions' settings as they are", () => {
  const info = registry.functions["rewards.base_height"];
  expect(paramsInSpec(info, {}, testSpec().managers, registry)).toBe(info.params);
});
