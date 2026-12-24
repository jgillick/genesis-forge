// Reading and changing a spec as plain JSON
import type { ManagerData, ObjectData, Registry, Schema, SpecData, SpecProblem } from "./api";

type Tag = "$ref" | "$fn" | "$obj" | "$tensor" | "$code";
const TAGS: Tag[] = ["$ref", "$fn", "$obj", "$tensor", "$code"];

export const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** A copy of a dict with only the keys that `keep` accepts. */
export const filterKeys = <T>(dict: Record<string, T>, keep: (key: string) => boolean): Record<string, T> =>
  Object.fromEntries(Object.entries(dict).filter(([key]) => keep(key)));

/** A copy of a dict with one key renamed, in the same order. */
export function renameKey<T>(dict: Record<string, T>, from: string, to: string): Record<string, T> {
  const renamed = Object.entries(dict).map(([key, value]) => [key === from ? to : key, value]);
  return Object.fromEntries(renamed);
}

/** The tag of a tagged value, like {"$ref": "actuators"}, or null for plain JSON. */
export function tagOf(value: unknown): Tag | null {
  const isObject = isPlainObject(value);
  if (!isObject) return null;
  return TAGS.find((tag) => tag in value) ?? null;
}

/** Something a $ref can point to. */
export interface RefTarget {
  id: string;
  /** Its class and base classes. It fits an argument that takes any of them. */
  kinds: string[];
  /** What the target is, when its id doesn't say */
  about?: string;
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
  }
  return targets;
}

/** A group of objects as words, like "30 Boxes" or "a Sphere". */
export function objectsLabel(objects: ObjectData): string {
  const { shape, count = 1 } = objects;
  if (count === 1) return `a ${shape}`;
  const plural = shape === "Box" ? "es" : "s";
  return `${count} ${shape}${plural}`;
}

/** Whether a target can go where these classes are allowed. True when either side doesn't say its classes. */
export function fitsRef(target: RefTarget, allowed: string[]): boolean {
  if (!allowed.length || !target.kinds.length) return true;
  return target.kinds.some((kind) => allowed.includes(kind));
}

/** The first sentence of a docstring, as plain text without the full stop. */
export function aboutOf(doc: string | null | undefined): string {
  const firstParagraph = (doc ?? "").split(/\n\s*\n/)[0];
  // A role like :class:`~module.Name` becomes module.Name
  const withoutRoles = firstParagraph.replace(/:\w+:`~?([^`]+)`/g, "$1");
  const plainText = withoutRoles.replace(/\s+/g, " ").replace(/`/g, "").trim();
  const firstSentence = plainText.split(/(?<=\.)\s/)[0];
  return firstSentence.replace(/\.$/, "");
}

/** The module in a function's full name, like "rewards" in "rewards.base_height". Empty if it has none. */
export function moduleOf(functionName: string): string {
  const lastDot = functionName.lastIndexOf(".");
  return lastDot === -1 ? "" : functionName.slice(0, lastDot);
}

/** Whether an MDP function of category `category` can go in a field that asks for category `wanted`. */
export function fitsCategory(category: string, wanted: string): boolean {
  if (wanted === "any") return true;
  // An interval event can be instant or last a while. Startup and reset events are always instant.
  if (wanted === "event") return category === "event" || category === "duration_event";
  if (wanted === "startup" || wanted === "reset") return category === "event";
  // Your own rewards, observations and terminations all subclass MdpFn, so the server can't tell
  // which is which. Offer them for all three. Events have base classes of their own.
  if (category === "any") return wanted === "reward" || wanted === "observation" || wanted === "termination";
  return category === wanted;
}

/** Whether a schema describes a value. Used to find which variant of an anyOf a value is. */
export function matches(schema: Schema, value: unknown): boolean {
  const tag = tagOf(value);
  if (schema["x-ref"]) return tag === "$ref";
  if (schema["x-fn"]) return tag === "$fn" || tag === "$code";
  if (schema["x-obj"]) return tag === "$obj";
  if (schema["x-tensor"]) return tag === "$tensor";
  if (schema.anyOf) return schema.anyOf.some((variant) => matches(variant, value));
  if (schema.enum) return schema.enum.includes(value);
  switch (schema.type) {
    case "null":
      return value === null;
    case "number":
      return typeof value === "number";
    case "integer":
      return typeof value === "number" && Number.isInteger(value);
    case "string":
      return typeof value === "string";
    case "boolean":
      return typeof value === "boolean";
    case "array":
      return Array.isArray(value) && (!schema.prefixItems || value.length === schema.prefixItems.length);
    case "object":
      return isPlainObject(value) && tag === null;
    default:
      return true;
  }
}

/** The value a field or a new list item starts with. */
export function defaultFor(schema: Schema, registry: Registry | null, targets: RefTarget[]): unknown {
  const allowedRefs = schema["x-ref"];
  if (allowedRefs) {
    const firstFit = targets.find((target) => fitsRef(target, allowedRefs));
    return { $ref: firstFit?.id ?? "" };
  }
  const wantedCategory = schema["x-fn"];
  if (wantedCategory) {
    const functions = Object.entries(registry?.functions ?? {});
    const firstFit = functions.find(([, info]) => fitsCategory(info.category, wantedCategory));
    return { $fn: firstFit?.[0] ?? "" };
  }
  if (schema["x-obj"]) return { $obj: schema["x-obj"], args: {} };
  if (schema["x-tensor"]) return { $tensor: [0], per_env: false };
  if (schema.anyOf) {
    const variant = schema.anyOf.find((option) => option.type !== "null") ?? schema.anyOf[0];
    return defaultFor(variant, registry, targets);
  }
  if (schema.enum) return schema.enum[0];
  switch (schema.type) {
    case "number":
    case "integer":
      return 0;
    case "string":
      return "";
    case "boolean":
      return false;
    case "null":
      return null;
    case "array":
      return (schema.prefixItems ?? []).map((item) => defaultFor(item, registry, targets) ?? 0);
    case "object": {
      const value: Record<string, unknown> = {};
      for (const name of schema.required ?? []) {
        value[name] = defaultFor(schema.properties?.[name] ?? {}, registry, targets);
      }
      return value;
    }
    default:
      return 0;
  }
}

/** A short name for one variant of an anyOf, for the menu that picks between them. */
export function variantLabel(schema: Schema): string {
  if (schema["x-ref"]) return "reference";
  if (schema["x-fn"]) return "function";
  // A NoisyValue is a number with random noise added on each reset
  if (schema["x-obj"] === "NoisyValue") return "with noise";
  if (schema["x-obj"]) return schema["x-obj"];
  if (schema["x-tensor"]) return "tensor";
  if (schema.enum) return "choice";
  if (schema.anyOf) return "any of";
  switch (schema.type) {
    case "null":
      return "none";
    case "number":
      return "number";
    case "integer":
      return "integer";
    case "string":
      return "text";
    case "boolean":
      return "yes / no";
    case "array":
      return schema.prefixItems ? `${schema.prefixItems.length} values` : "list";
    case "object":
      // Without fixed keys, a dict's keys are joint, link or item names, or patterns that match them
      return schema.title ?? (schema.properties ? "settings" : "per name");
    default:
      return "value";
  }
}

/** The problems found at exactly this path. */
export const problemsAt = (problems: SpecProblem[], path: string) =>
  problems.filter((problem) => problem.where === path);

/** A manager's type, like "reward". It's "unknown" until the catalog loads, or if the class isn't in it. */
export const managerType = (registry: Registry | null, manager: ManagerData) =>
  registry?.managers[manager.class]?.type ?? "unknown";

/** The path of a manager in the server's problems, as its validate() writes it. */
export const managerPath = (index: number, id: string) => `managers[${index}] (${id})`;

/**
 * The name of the manager argument that holds an item, like "cfg" for a reward. The argument is
 * a dict of items that each hold a function.
 */
export function itemParam(manager: ManagerData, key: string): string | undefined {
  return Object.keys(manager.args).find((param) => {
    const items = manager.args[param];
    return isPlainObject(items) && isPlainObject(items[key]) && "fn" in items[key];
  });
}

/** How many times a value refers to an id with a $ref, at any depth. */
export function countRefs(value: unknown, id: string): number {
  const countIn = (items: unknown[]) => items.reduce<number>((total, item) => total + countRefs(item, id), 0);
  const isList = Array.isArray(value);
  if (isList) return countIn(value);
  const isObject = isPlainObject(value);
  if (!isObject) return 0;
  const isRef = tagOf(value) === "$ref";
  if (isRef) return value.$ref === id ? 1 : 0;
  return countIn(Object.values(value));
}

/** A copy of a value where each $ref to `from` points to `to` instead. */
export function renameRefs<T>(value: T, from: string, to: string): T {
  const isList = Array.isArray(value);
  if (isList) return value.map((item) => renameRefs(item, from, to)) as T;
  const isObject = isPlainObject(value);
  if (!isObject) return value;
  const isRef = tagOf(value) === "$ref";
  if (isRef) return (value.$ref === from ? { ...value, $ref: to } : value) as T;
  const renamed = Object.entries(value).map(([key, item]) => [key, renameRefs(item, from, to)]);
  return Object.fromEntries(renamed) as T;
}

/** Names a $ref uses for parts of the scene, so no manager can have them. The server refuses them too. */
const RESERVED_IDS = ["robot", "terrain", "terrain_layout", "sensors", "camera", "objects"];

/** The reason something can't be named `name`, or null if it can. */
export function nameProblem(name: string, taken: string[]): string | null {
  const isTaken = taken.includes(name);
  if (isTaken) return `'${name}' is already taken.`;
  // Exported code uses the name for a Python attribute
  const isIdentifier = /^[A-Za-z_]\w*$/.test(name);
  return isIdentifier ? null : "Use letters, digits and _, and don't start with a digit.";
}

/** The reason a manager can't have this id, or null if it can. */
export function managerIdProblem(id: string, taken: string[]): string | null {
  const isReserved = RESERVED_IDS.includes(id);
  if (isReserved) return `'${id}' already means part of the scene.`;
  return nameProblem(id, taken);
}

/** An id for a new manager, like "reward_manager" for a RewardManager, with a number at the end if it's taken. */
export function newManagerId(className: string, taken: string[]): string {
  const base = className.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
  let id = base;
  for (let suffix = 2; taken.includes(id); suffix++) id = `${base}_${suffix}`;
  return id;
}

/** Whether a pattern matches all of a joint or link name, like Python's re.fullmatch. False for a broken pattern. */
export function fullMatch(pattern: string, name: string): boolean {
  try {
    return new RegExp(`^(?:${pattern})$`).test(name);
  } catch {
    return false;
  }
}

/** Whether a pattern is the exact name, or a regex that matches all of it. Same as genesis_forge.utils.name_matches. */
export const nameMatches = (pattern: string, name: string) => pattern === name || fullMatch(pattern, name);

/** A pattern that matches only this name. Escapes characters like dots, which mean something in a regex. */
export const exactPattern = (name: string) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Patterns for groups of similar names, like ".*_hip_joint" for every hip or "FL_.*" for one leg.
 * Each name is split at its first underscore. A pattern is kept if it matches more than one name,
 * but not all of them.
 */
export function groupPatterns(names: string[]): { pattern: string; count: number }[] {
  const candidates = new Set<string>();
  for (const name of names) {
    const split = name.indexOf("_");
    const hasTwoParts = split > 0 && split < name.length - 1;
    if (!hasTwoParts) continue;
    candidates.add(`${exactPattern(name.slice(0, split))}_.*`);
    candidates.add(`.*_${exactPattern(name.slice(split + 1))}`);
  }
  const counted = [...candidates].map((pattern) => {
    const matched = names.filter((name) => fullMatch(pattern, name));
    return { pattern, count: matched.length };
  });
  const groups = counted.filter(({ count }) => count > 1 && count < names.length);
  return groups.sort((first, second) => first.pattern.localeCompare(second.pattern));
}

// Words in argument names that read better spelled out
const WORDS: Record<string, string> = {
  pos: "position",
  quat: "rotation",
  euler: "Euler",
  vel: "velocity",
  ang: "angular",
  lin: "linear",
  num: "number of",
  idx: "index",
  cfg: "settings",
  fov: "field of view",
  res: "resolution",
  lookat: "look at",
  dt: "time step",
  kp: "Kp",
  kv: "Kv",
  id: "ID",
  imu: "IMU",
  dof: "DOF",
  dofs: "DOFs",
  frictionloss: "friction loss",
  obs: "observations",
  len: "length",
};
// Units at the end of an argument's name, which a label shows in brackets
const UNITS: Record<string, string> = { sec: "s", s: "s", m: "m", rad: "rad", deg: "°", hz: "Hz" };

/** Text with its first letter in upper case. */
export const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** A noun with "a" or "an" before it. */
export function withArticle(noun: string): string {
  const startsWithVowel = /^[aeiou]/.test(noun);
  return `${startsWithVowel ? "an" : "a"} ${noun}`;
}

/**
 * An argument's name as a label, like "Max episode length (s)" for max_episode_length_sec. The
 * forms show the name itself on hover, since the code, the docs and the spec use it.
 */
export function humanize(name: string): string {
  const words = name
    .split("_")
    .filter(Boolean)
    .map((word) => word.toLowerCase());
  // A name that is only a unit, like "s", is the argument's name and not its unit
  const unit = words.length > 1 ? UNITS[words[words.length - 1]] : undefined;
  if (unit) words.pop();

  const spelledOut = words.map((word, index) => {
    // At the end, "num" is the count of what comes before it, like decimate_face_num
    const isCount = word === "num" && index > 0 && index === words.length - 1;
    return isCount ? "count" : (WORDS[word] ?? word);
  });
  const label = capitalize(spelledOut.join(" "));
  return unit ? `${label} (${unit})` : label;
}

/** Items grouped by a key. Groups and their items keep the order they first appear in. */
export function groupBy<T>(items: T[], keyOf: (item: T) => string): [string, T[]][] {
  const groups = new Map<string, T[]>();
  for (const item of items) {
    const key = keyOf(item);
    groups.set(key, [...(groups.get(key) ?? []), item]);
  }
  return [...groups.entries()];
}

/** The schema of a list of `length` numbers, like a position or a quaternion. */
export const vector = (length: number): Schema => ({
  type: "array",
  prefixItems: Array(length).fill({ type: "number" }),
});
