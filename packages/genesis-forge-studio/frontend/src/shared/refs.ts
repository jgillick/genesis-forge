// What a $ref in a spec can point to, and finding and renaming the refs to something
import type { ManagerData, ParamInfo, Registry, SpecData } from "./api";
import { itemEntries, managerType } from "./managers";
import { isPlainObject, mapValues, renameKey, tagOf } from "./json";
import { objectsLabel } from "./words";

/** Something a $ref can point to. */
export interface RefTarget {
  id: string;
  /** Its class and base classes. It fits an argument that takes any of them. */
  kinds: string[];
  /** What to call it, when its id is long */
  label?: string;
  /** What the target is, when its id doesn't say */
  about?: string;
  /** The arguments it takes. Only a manager's condition has them. */
  params?: Record<string, ParamInfo>;
}

/**
 * The functions of a manager's items, like a reward's. Their names match the server's
 * item_functions. A method of a function, like terrain_level's subterrain, is a target too.
 */
function functionTargets(manager: ManagerData, registry: Registry | null): RefTarget[] {
  return itemEntries(manager).flatMap(({ ref, name, fn }) => {
    const fnName = tagOf(fn) === "$fn" ? String(fn.$fn) : null;
    if (fnName === null) return [];
    const label = `${manager.id} › ${name}`;
    const methods = registry?.functions[fnName]?.methods ?? [];
    return [
      { id: ref, kinds: ["MdpFn"], label },
      ...methods.map((method) => ({ id: `${ref}.${method}`, kinds: ["method"], label: `${label} › ${method}` })),
    ];
  });
}

/** A manager's methods that make a condition, like the velocity command's when_stopped. */
function conditionTargets(manager: ManagerData, registry: Registry | null): RefTarget[] {
  const conditions = registry?.managers[manager.class]?.conditions ?? {};
  return Object.entries(conditions).map(([name, { params }]) => ({
    id: `${manager.id}.${name}`,
    kinds: ["condition"],
    label: `${manager.id} › ${name}`,
    params,
  }));
}

/** Everything in the spec a $ref can point to. The scene's part matches the server's scene_ref_kinds. */
export function refTargets(spec: SpecData, registry: Registry | null): RefTarget[] {
  const targets: RefTarget[] = [
    { id: "robot", kinds: ["RigidEntity"], about: "the robot" },
    // The ground is an entity too, so it's offered wherever the robot is. Its label says it isn't the robot.
    { id: "terrain", kinds: ["RigidEntity"], about: "the ground, not the robot" },
  ];
  if (spec.scene.terrain.type === "layout") targets.push({ id: "terrain_layout", kinds: ["TerrainLayout"] });
  for (const [name, sensor] of Object.entries(spec.scene.sensors ?? {})) {
    // The class of the sensor Genesis builds, the same as the server's SensorSpec.kind
    const isFullName = sensor.type.endsWith("Sensor");
    const kind = isFullName ? sensor.type : `${sensor.type}Sensor`;
    targets.push({ id: `sensors.${name}`, kinds: [kind] });
  }
  for (const [name, objects] of Object.entries(spec.scene.objects ?? {})) {
    targets.push({ id: `objects.${name}`, kinds: ["RigidEntity"], about: objectsLabel(objects) });
  }
  for (const manager of spec.managers) {
    targets.push({ id: manager.id, kinds: registry?.managers[manager.class]?.kinds ?? [] });
    targets.push(...conditionTargets(manager, registry));
    targets.push(...functionTargets(manager, registry));
  }
  return targets;
}

/** Whether a target can go where these classes are allowed. True when either side doesn't say its classes. */
export function fitsRef(target: RefTarget, allowed: string[]): boolean {
  if (!allowed.length || !target.kinds.length) return true;
  return target.kinds.some((kind) => allowed.includes(kind));
}

/** Whether a $ref points to an id, or to a part of it, like a manager's item. */
const pointsInto = (ref: unknown, id: string) => ref === id || String(ref).startsWith(`${id}.`);

/** How many times a value refers to an id, or a part of it, with a $ref, at any depth. */
export function countRefs(value: unknown, id: string): number {
  const countIn = (items: unknown[]) => items.reduce<number>((total, item) => total + countRefs(item, id), 0);
  const isList = Array.isArray(value);
  if (isList) return countIn(value);
  const isObject = isPlainObject(value);
  if (!isObject) return 0;
  const isRef = tagOf(value) === "$ref";
  const inside = countIn(Object.values(value));
  return isRef && pointsInto(value.$ref, id) ? inside + 1 : inside;
}

/** How many times the arguments of these managers refer to an id, or a part of it, with a $ref. */
export const countManagerRefs = (managers: ManagerData[], id: string) =>
  managers.reduce((total, manager) => total + countRefs(manager.args, id), 0);

/** A copy of a value where each $ref to `from`, or a part of it, points to `to` instead. */
export function renameRefs<T>(value: T, from: string, to: string): T {
  const isList = Array.isArray(value);
  if (isList) return value.map((item) => renameRefs(item, from, to)) as T;
  const isObject = isPlainObject(value);
  if (!isObject) return value;
  const isRef = tagOf(value) === "$ref";
  const renamed = mapValues(value, (item) => renameRefs(item, from, to));
  const isRenamed = isRef && pointsInto(value.$ref, from);
  if (isRenamed) {
    const part = String(value.$ref).slice(from.length);
    renamed.$ref = `${to}${part}`;
  }
  return renamed as T;
}

/** The reward that a curriculum function or condition names in its settings, or null. */
function rewardNamedBy(fn: Record<string, unknown>, registry: Registry | null): string | null {
  const category = registry?.functions[String(fn.$fn)]?.category ?? "";
  const canNameReward = category === "curriculum" || category === "condition";
  const reward = isPlainObject(fn.args) ? fn.args.reward : undefined;
  return canNameReward && typeof reward === "string" ? reward : null;
}

/** How many of the curriculum's functions and conditions name this reward, at any depth of a value. */
export function countRewardNames(value: unknown, registry: Registry | null, reward: string): number {
  const countIn = (items: unknown[]) =>
    items.reduce<number>((total, item) => total + countRewardNames(item, registry, reward), 0);
  const isList = Array.isArray(value);
  if (isList) return countIn(value);
  const isObject = isPlainObject(value);
  if (!isObject) return 0;
  const isNamed = rewardNamedBy(value, registry) === reward;
  return countIn(Object.values(value)) + (isNamed ? 1 : 0);
}

/**
 * A copy of the managers where the curriculum's functions and conditions that name the reward
 * `from` name `to` instead. They name a reward by its text, not with a $ref.
 */
export function renameRewardNames(managers: ManagerData[], registry: Registry | null, from: string, to: string) {
  const renameIn = (value: unknown): unknown => {
    const isList = Array.isArray(value);
    if (isList) return value.map(renameIn);
    const isObject = isPlainObject(value);
    if (!isObject) return value;
    const renamed = mapValues(value, renameIn);
    const isNamed = rewardNamedBy(value, registry) === from;
    const { args } = renamed;
    return isNamed && isPlainObject(args) ? { ...renamed, args: { ...args, reward: to } } : renamed;
  };
  return managers.map((manager) => ({ ...manager, args: mapValues(manager.args, renameIn) }));
}

/** Where an item is in a spec's managers, like the reward "height" in the argument "cfg" of "rewards". */
export interface ItemPlace {
  managerId: string;
  param: string;
  name: string;
}

const itemRef = ({ managerId, param, name }: ItemPlace) => `${managerId}.${param}.${name}`;

const isRewardIn = (managers: ManagerData[], registry: Registry | null, { managerId }: ItemPlace) =>
  managers.some((manager) => manager.id === managerId && managerType(registry, manager) === "reward");

/** How many places in the spec use an item, by a $ref or by a reward's name. */
export function countItemUses(managers: ManagerData[], registry: Registry | null, item: ItemPlace): number {
  const refs = countManagerRefs(managers, itemRef(item));
  const isReward = isRewardIn(managers, registry, item);
  if (!isReward) return refs;
  const names = managers.map((manager) => countRewardNames(manager.args, registry, item.name));
  return names.reduce((total, count) => total + count, refs);
}

/** A copy of the managers where an item has another name, and everything that uses it does too. */
export function renameItem(managers: ManagerData[], registry: Registry | null, item: ItemPlace, to: string) {
  const { managerId, param, name } = item;
  const withItem = managers.map((manager) => {
    const items = manager.args[param];
    const hasItem = manager.id === managerId && isPlainObject(items);
    return hasItem ? { ...manager, args: { ...manager.args, [param]: renameKey(items, name, to) } } : manager;
  });
  const withRefs = renameRefs(withItem, itemRef(item), itemRef({ ...item, name: to }));
  const isReward = isRewardIn(managers, registry, item);
  return isReward ? renameRewardNames(withRefs, registry, name, to) : withRefs;
}
