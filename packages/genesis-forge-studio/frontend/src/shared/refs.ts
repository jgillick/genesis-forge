// What a $ref in a spec can point to, and finding and renaming the refs to something
import type { ManagerData, Registry, SpecData } from "./api";
import { isPlainObject, tagOf } from "./json";
import { objectsLabel } from "./words";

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

/** Whether a target can go where these classes are allowed. True when either side doesn't say its classes. */
export function fitsRef(target: RefTarget, allowed: string[]): boolean {
  if (!allowed.length || !target.kinds.length) return true;
  return target.kinds.some((kind) => allowed.includes(kind));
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

/** How many times the arguments of these managers refer to an id with a $ref. */
export const countManagerRefs = (managers: ManagerData[], id: string) =>
  managers.reduce((total, manager) => total + countRefs(manager.args, id), 0);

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
