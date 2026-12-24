// Reading and changing a spec as plain JSON
import type { ManagerData, ObjectData, Registry, Schema, SpecData, SpecProblem } from "./api";

export type Tag = "$ref" | "$fn" | "$obj" | "$tensor" | "$code";
const TAGS: Tag[] = ["$ref", "$fn", "$obj", "$tensor", "$code"];

export const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** The tag of a tagged value, like {"$ref": "actuators"}, or null for plain JSON. */
export function tagOf(value: unknown): Tag | null {
  if (!isPlainObject(value)) return null;
  return TAGS.find((tag) => tag in value) ?? null;
}

/** Something a $ref can point to, and the class names that make it fit an argument. */
export interface RefTarget {
  id: string;
  kinds: string[];
  /** What it is, when the id doesn't say */
  about?: string;
}

/** Everything in the spec a $ref can point to, the same as the server's scene_ref_kinds. */
export function refTargets(spec: SpecData, registry: Registry | null): RefTarget[] {
  const targets: RefTarget[] = [
    { id: "robot", kinds: ["RigidEntity"], about: "the robot" },
    // The ground is an entity too, so it fits wherever the robot does; it's rarely what's meant
    { id: "terrain", kinds: ["RigidEntity"], about: "the ground, not the robot" },
  ];
  if (spec.scene.terrain.type === "layout") targets.push({ id: "terrain_layout", kinds: ["TerrainLayout"] });
  for (const [name, sensor] of Object.entries(spec.scene.sensors ?? {})) {
    // The class Genesis gives the built sensor, as SensorSpec.kind names it
    const kind = sensor.type.endsWith("Sensor") ? sensor.type : `${sensor.type}Sensor`;
    targets.push({ id: `sensors.${name}`, kinds: [kind] });
  }
  for (const [name, obj] of Object.entries(spec.scene.objects ?? {})) {
    targets.push({ id: `objects.${name}`, kinds: ["RigidEntity"], about: objectsLabel(obj) });
  }
  for (const manager of spec.managers) {
    targets.push({ id: manager.id, kinds: registry?.managers[manager.class]?.kinds ?? [] });
  }
  return targets;
}

/** A group of objects as words, like "30 Boxes" or "a Sphere". */
export function objectsLabel(obj: ObjectData): string {
  const count = obj.count ?? 1;
  if (count === 1) return `a ${obj.shape}`;
  return `${count} ${obj.shape}${obj.shape === "Box" ? "es" : "s"}`;
}

export const fitsRef = (target: RefTarget, allowed: string[]) =>
  !allowed.length || !target.kinds.length || target.kinds.some((k) => allowed.includes(k));

/** What a docstring says something does: its first sentence, as plain text without the full stop. */
export function aboutOf(doc: string | null | undefined): string {
  return (doc ?? "")
    .split(/\n\s*\n/)[0]
    .replace(/:\w+:`~?([^`]+)`/g, "$1")
    .replace(/\s+/g, " ")
    .replace(/`/g, "")
    .trim()
    .split(/(?<=\.)\s/)[0]
    .replace(/\.$/, "");
}

/** Whether an MDP function of ``category`` can go where ``wanted`` is asked for. */
export function fitsCategory(category: string, wanted: string): boolean {
  if (wanted === "any") return true;
  // An interval event can last or not; a startup or reset event happens all at once
  if (wanted === "event") return category === "event" || category === "duration_event";
  if (wanted === "startup" || wanted === "reset") return category === "event";
  // Your own functions can't be told apart as rewards, observations or terminations (they share
  // MdpFn), so they're offered for all three; events have bases of their own
  if (category === "any") return wanted === "reward" || wanted === "observation" || wanted === "termination";
  return category === wanted;
}

/** Whether a value is one a schema describes, for picking which of anyOf's variants it is. */
export function matches(schema: Schema, value: unknown): boolean {
  const tag = tagOf(value);
  if (schema["x-ref"]) return tag === "$ref";
  if (schema["x-fn"]) return tag === "$fn" || tag === "$code";
  if (schema["x-obj"]) return tag === "$obj";
  if (schema["x-tensor"]) return tag === "$tensor";
  if (schema.anyOf) return schema.anyOf.some((s) => matches(s, value));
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

/** A new value for a schema, for when a field is set or a list item added. */
export function defaultFor(schema: Schema, registry: Registry | null, targets: RefTarget[]): unknown {
  if (schema["x-ref"]) {
    const target = targets.find((t) => fitsRef(t, schema["x-ref"]!));
    return { $ref: target?.id ?? "" };
  }
  if (schema["x-fn"]) {
    const name = Object.entries(registry?.functions ?? {}).find(([, f]) =>
      fitsCategory(f.category, schema["x-fn"]!),
    )?.[0];
    return { $fn: name ?? "" };
  }
  if (schema["x-obj"]) return { $obj: schema["x-obj"], args: {} };
  if (schema["x-tensor"]) return { $tensor: [0], per_env: false };
  if (schema.anyOf) {
    const variant = schema.anyOf.find((s) => s.type !== "null") ?? schema.anyOf[0];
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

/** A short name for one of anyOf's variants, for the picker. */
export function variantLabel(schema: Schema): string {
  if (schema["x-ref"]) return "reference";
  if (schema["x-fn"]) return "function";
  // A value with random noise added on each reset, which is what NoisyValue is for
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
      // A dict keyed by joint, link or term name, or by a pattern matching them
      return schema.title ?? (schema.properties ? "settings" : "per name");
    default:
      return "value";
  }
}

/** The problems found at exactly this path. */
export const problemsAt = (problems: SpecProblem[], path: string) => problems.filter((p) => p.where === path);

/** A manager's type, like "reward", as the catalog has it, or "unknown" before it's read. */
export const managerType = (registry: Registry | null, manager: ManagerData) =>
  registry?.managers[manager.class]?.type ?? "unknown";

/** Where a manager's problems are reported, as the server's validate() writes it. */
export const managerPath = (index: number, id: string) => `managers[${index}] (${id})`;

/**
 * Which of a manager's arguments holds the item of this name, like "cfg" for a reward: a dict
 * whose items each hold a function.
 */
export function itemParam(manager: ManagerData, key: string): string | undefined {
  return Object.keys(manager.args).find((param) => {
    const items = manager.args[param];
    return isPlainObject(items) && isPlainObject(items[key]) && "fn" in items[key];
  });
}

/** Each $ref in a value, for finding what points at a manager. */
export function countRefs(value: unknown, id: string): number {
  if (Array.isArray(value)) return value.reduce<number>((n, item) => n + countRefs(item, id), 0);
  if (!isPlainObject(value)) return 0;
  if (tagOf(value) === "$ref") return value.$ref === id ? 1 : 0;
  return Object.values(value).reduce<number>((n, item) => n + countRefs(item, id), 0);
}

/** A copy of a value with each $ref to ``from`` pointing to ``to`` instead. */
export function renameRefs<T>(value: T, from: string, to: string): T {
  if (Array.isArray(value)) return value.map((item) => renameRefs(item, from, to)) as T;
  if (!isPlainObject(value)) return value;
  if (tagOf(value) === "$ref") return (value.$ref === from ? { ...value, $ref: to } : value) as T;
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, renameRefs(v, from, to)])) as T;
}

/** Names a $ref already uses for part of the scene, so a manager can't have one. The server refuses them too. */
const RESERVED_IDS = ["robot", "terrain", "terrain_layout", "sensors", "camera", "objects"];

/** Why something can't be renamed to `name`, or null if it can. */
export function nameProblem(name: string, taken: string[]): string | null {
  if (taken.includes(name)) return `'${name}' is already taken.`;
  // It's an attribute's name in exported code
  const isIdentifier = /^[A-Za-z_]\w*$/.test(name);
  return isIdentifier ? null : "Use letters, digits and _, and don't start with a digit.";
}

/** Why a manager can't have this id, or null if it can. */
export function managerIdProblem(id: string, taken: string[]): string | null {
  if (RESERVED_IDS.includes(id)) return `'${id}' already means part of the scene.`;
  return nameProblem(id, taken);
}

/** An id like "reward_manager" for a new RewardManager, not already taken. */
export function newManagerId(cls: string, taken: string[]): string {
  const base = cls.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
  let id = base;
  for (let n = 2; taken.includes(id); n++) id = `${base}_${n}`;
  return id;
}

/** Whether a joint or link name matches a pattern in full, as Genesis Forge's re.fullmatch does. */
export function fullMatch(pattern: string, name: string): boolean {
  try {
    return new RegExp(`^(?:${pattern})$`).test(name);
  } catch {
    return false;
  }
}

/** Like genesis_forge.utils.name_matches: the exact name, or a regex matching all of it. */
export const nameMatches = (pattern: string, name: string) => pattern === name || fullMatch(pattern, name);

/** A name as a pattern that matches just it, for names with dots and the like in them. */
export const exactPattern = (name: string) => name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * Patterns for the groups names fall into, like ".*_hip_joint" for every hip or "FL_.*" for one
 * leg, read off the names' first word and the rest of them. Only those matching more than one.
 */
export function groupPatterns(names: string[]): { pattern: string; count: number }[] {
  const candidates = new Set<string>();
  for (const name of names) {
    const cut = name.indexOf("_");
    if (cut <= 0 || cut === name.length - 1) continue;
    candidates.add(`${exactPattern(name.slice(0, cut))}_.*`);
    candidates.add(`.*_${exactPattern(name.slice(cut + 1))}`);
  }
  return [...candidates]
    .map((pattern) => ({ pattern, count: names.filter((n) => fullMatch(pattern, n)).length }))
    .filter((g) => g.count > 1 && g.count < names.length)
    .sort((a, b) => a.pattern.localeCompare(b.pattern));
}

// Words in argument names that read better spelled out, and units that go in brackets at the end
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
const UNITS: Record<string, string> = { sec: "s", s: "s", m: "m", rad: "rad", deg: "°", hz: "Hz" };

/**
 * An argument's name as a label, like "Max episode length (s)" for max_episode_length_sec. The
 * name itself is still what the code, the docs and the spec call it, so it's shown on hover.
 */
export function humanize(name: string): string {
  const words = name.split("_").filter(Boolean);
  const unit = words.length > 1 ? UNITS[words[words.length - 1].toLowerCase()] : undefined;
  if (unit) words.pop();
  // A num at the end is the count of what comes before it, like decimate_face_num
  const last = words.length - 1;
  const text = words
    .map((w, i) => (i > 0 && i === last && w === "num" ? "count" : (WORDS[w.toLowerCase()] ?? w.toLowerCase())))
    .join(" ");
  const label = text.charAt(0).toUpperCase() + text.slice(1);
  return unit ? `${label} (${unit})` : label;
}

/** Group a list by a key, keeping the order things were first seen in. */
export function groupBy<T>(items: T[], key: (item: T) => string): [string, T[]][] {
  const groups = new Map<string, T[]>();
  for (const item of items) {
    const k = key(item);
    groups.set(k, [...(groups.get(k) ?? []), item]);
  }
  return [...groups.entries()];
}

/** The schema of a list of n numbers, like a position or a quaternion. */
export const vector = (n: number): Schema => ({ type: "array", prefixItems: Array(n).fill({ type: "number" }) });
