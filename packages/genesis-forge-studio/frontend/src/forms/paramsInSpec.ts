// The settings of a curriculum's functions, which depend on the rest of the spec: which rewards
// there are, and which settings another function has
import type { FunctionInfo, ManagerData, ParamInfo, Registry, Schema } from "../shared/api";
import { filterKeys, isPlainObject, mapValues, tagOf } from "../shared/json";
import { itemEntries, managerType } from "../shared/managers";
import { isIterationDict, isNullType } from "../shared/schemas";

type Params = Record<string, ParamInfo>;

/** The settings that hold values for what a curriculum function changes */
const VALUE_PARAMS = ["iterations", "increment", "limit"];

/**
 * A function's settings, with the choices the spec has for them. For example, a curriculum's
 * reward is picked from the spec's rewards.
 */
export function paramsInSpec(
  info: FunctionInfo,
  args: Record<string, unknown>,
  managers: ManagerData[],
  registry: Registry | null,
): Params {
  const isCurriculum = info.category === "curriculum";
  const canNameReward = isCurriculum || info.category === "condition";
  let params = info.params;
  if (canNameReward) params = withRewardNames(params, managers, registry);
  if (isCurriculum) {
    params = withTargetParam(params, args, managers, registry);
    params = withCommandNames(params, args, managers);
    params = withOneSchedule(params, args);
  }
  return params;
}

/** Makes `reward` a choice of the spec's rewards. */
function withRewardNames(params: Params, managers: ManagerData[], registry: Registry | null): Params {
  const isRewardName = params.reward?.schema.type === "string";
  const rewardManagers = managers.filter((manager) => managerType(registry, manager) === "reward");
  const names = rewardManagers.flatMap((manager) => itemEntries(manager).map((entry) => entry.name));
  if (!isRewardName || !names.length) return params;
  return { ...params, reward: { ...params.reward, schema: { enum: names } } };
}

/**
 * For fn_param: makes `param` a choice of the target function's settings. The values to set get
 * the schema of the one that's picked.
 */
function withTargetParam(
  params: Params,
  args: Record<string, unknown>,
  managers: ManagerData[],
  registry: Registry | null,
): Params {
  const takesFunction = params.target?.schema["x-ref"]?.includes("MdpFn");
  const targetRef = tagOf(args.target) === "$ref" ? (args.target as { $ref: unknown }).$ref : null;
  if (!takesFunction || !params.param || targetRef === null) return params;

  const target = managers.flatMap(itemEntries).find((entry) => entry.ref === targetRef);
  const targetParams = registry?.functions[String(target?.fn.$fn)]?.params ?? {};
  const names = Object.keys(targetParams).filter((name) => !targetParams[name].deprecated);
  if (!names.length) return params;
  const withNames = { ...params, param: { ...params.param, schema: { enum: names } } };

  const picked = targetParams[String(args.param)];
  if (!picked || !params.iterations) return withNames;
  const withPickedValues = (schema: Schema): Schema =>
    isIterationDict(schema) ? { ...schema, additionalProperties: picked.schema } : schema;
  return { ...withNames, iterations: withVariants(params.iterations, withPickedValues) };
}

/**
 * For command_range: gives the values one field for each part of the command's range, like
 * lin_vel_x. A command with a single range has no parts, so its values aren't by name.
 */
function withCommandNames(params: Params, args: Record<string, unknown>, managers: ManagerData[]): Params {
  const takesCommand = params.command?.schema["x-ref"]?.includes("CommandManager");
  const commandId = tagOf(args.command) === "$ref" ? (args.command as { $ref: unknown }).$ref : null;
  const range = managers.find((manager) => manager.id === commandId)?.args.range;
  if (!takesCommand || range === undefined) return params;

  const names = isPlainObject(range) ? Object.keys(range) : null;
  const withNames = (schema: Schema): Schema => {
    const values = isIterationDict(schema) ? schema.additionalProperties : undefined;
    return typeof values === "object" ? { ...schema, additionalProperties: byName(values, names) } : schema;
  };
  return mapValues(params, (param, name) => {
    const holdsValues = VALUE_PARAMS.includes(name);
    if (!holdsValues) return param;
    const isSchedule = name === "iterations";
    return isSchedule ? withVariants(param, withNames) : { ...param, schema: byName(param.schema, names) };
  });
}

/** A schema that takes a value or a dict of them, as only the dict with these names, or only the value. */
function byName(schema: Schema, names: string[] | null): Schema {
  const variants = schema.anyOf ?? [schema];
  const dict = variants.find((variant) => variant.type === "object");
  const nulls = variants.filter(isNullType);
  if (!names) return { anyOf: variants.filter((variant) => variant !== dict) };
  const value = typeof dict?.additionalProperties === "object" ? dict.additionalProperties : {};
  const properties = Object.fromEntries(names.map((name) => [name, value]));
  return { anyOf: [{ type: "object", properties }, ...nulls] };
}

/**
 * Leaves out the settings that don't go with the ones that are set. The values change either at
 * set iterations, or by an increment up to a limit.
 */
function withOneSchedule(params: Params, args: Record<string, unknown>): Params {
  if (!params.iterations || !params.increment) return params;
  const hasIncrement = args.increment != null;
  const hasIterations = args.iterations != null;
  const isLeftOut = (name: string) => {
    if (name in args) return false;
    if (name === "iterations") return hasIncrement;
    if (name === "increment") return hasIterations;
    return name === "limit" && !hasIncrement;
  };
  const kept = filterKeys(params, (name) => !isLeftOut(name));
  // What the function changes comes before the values it sets
  const isValue = (name: string) => VALUE_PARAMS.includes(name);
  return { ...filterKeys(kept, (name) => !isValue(name)), ...filterKeys(kept, isValue) };
}

/** A setting, with each variant of its schema changed. */
function withVariants(param: ParamInfo, change: (schema: Schema) => Schema): ParamInfo {
  const { schema } = param;
  const changed = schema.anyOf ? { ...schema, anyOf: schema.anyOf.map(change) } : change(schema);
  return { ...param, schema: changed };
}
