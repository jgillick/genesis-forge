// What the builder has selected: how it's found from a problem or a $ref, and kept in the URL
import type { SpecData } from "../shared/api";
import { hashParams } from "../app/nav";
import { PART_IDS } from "../parts/parts";
import type { PartId } from "../parts/parts";
import { isPlainObject } from "../shared/json";
import { itemEntries } from "../shared/managers";

export type Selection =
  | { kind: "link"; name: string }
  /** A <site> of an MJCF robot, by name */
  | { kind: "site"; name: string }
  | { kind: "sensor"; name: string }
  /** A group of objects in the scene, like obstacles, by name */
  | { kind: "object"; name: string }
  /** A manager, and maybe one of its items, like a reward, by name */
  | { kind: "manager"; id: string; item?: string }
  | { kind: "scene"; part: ScenePart }
  /** A part of the spec, with none of its rows open */
  | { kind: "part"; part: PartId }
  /** Nothing, with the panel closed */
  | null;

/** Where to add a sensor: on a link (null means the first link), or on an MJCF site. */
export type Mount = { link: string | null } | { site: string };

const SCENE_PARTS = [
  "robot",
  "terrain",
  "camera",
  "env",
  "simulation",
  "training",
  "network",
  "algorithm",
  "runner",
  "imports",
] as const;
export type ScenePart = (typeof SCENE_PARTS)[number];

// The URL's "item" while the panel is closed. Without an item, a spec opens on its first part.
const CLOSED = "none";

// Matches "managers[4] (rewards)", and an item after it, like ".cfg.height". The groups are the
// manager's index, the argument that holds the item, and the item's name.
const MANAGER_PATH = /^managers\[(\d+)\][^.]*(?:\.([^.]+)\.([^.]+))?/;
const SENSOR_PATH = /^scene\.sensors\.([^.]+)/;
const OBJECT_PATH = /^scene\.objects\.([^.[]+)/;

// The scene part to open for a problem whose path starts like this
const PART_BY_PATH_START: [string, ScenePart][] = [
  ["scene.terrain", "terrain"],
  ["scene.camera", "camera"],
  ["scene.robot", "robot"],
  ["env", "env"],
  ["training.cfg.actor", "network"],
  ["training.cfg.critic", "network"],
  ["training.cfg.algorithm", "algorithm"],
  ["training.cfg", "runner"],
  ["training", "training"],
];

/** What to open for a problem, from the path the server reports it at. */
export function selectionFor(where: string, spec: SpecData): Selection {
  const managerMatch = MANAGER_PATH.exec(where);
  if (managerMatch) {
    const [, index, param, key] = managerMatch;
    const manager = spec.managers[Number(index)];
    if (!manager) return null;
    // A path like "managers[4] (rewards).cfg.height.fn" is inside an item, so open that item
    const items = param ? manager.args[param] : undefined;
    const isItem = isPlainObject(items) && isPlainObject(items[key]) && "fn" in items[key];
    return isItem ? { kind: "manager", id: manager.id, item: key } : { kind: "manager", id: manager.id };
  }
  const sensorMatch = SENSOR_PATH.exec(where);
  if (sensorMatch) return { kind: "sensor", name: sensorMatch[1] };
  const objectMatch = OBJECT_PATH.exec(where);
  if (objectMatch) return { kind: "object", name: objectMatch[1] };
  if (where === "imports") return { kind: "scene", part: "imports" };
  const knownStart = PART_BY_PATH_START.find(([start]) => where.startsWith(start));
  return { kind: "scene", part: knownStart ? knownStart[1] : "simulation" };
}

/** What to open for a $ref, like "robot", "sensors.imu", a manager's id or one of its functions. */
export function selectionForRef(ref: string, spec: SpecData): Selection {
  if (ref === "robot" || ref === "terrain") return { kind: "scene", part: ref };
  if (ref === "terrain_layout") return { kind: "scene", part: "terrain" };
  const sensorPrefix = "sensors.";
  const isSensor = ref.startsWith(sensorPrefix);
  if (isSensor) return { kind: "sensor", name: ref.slice(sensorPrefix.length) };
  const objectPrefix = "objects.";
  const isObject = ref.startsWith(objectPrefix);
  if (isObject) return { kind: "object", name: ref.slice(objectPrefix.length) };
  for (const manager of spec.managers) {
    // The $ref can also be to a method of the item's function
    const item = itemEntries(manager).find((entry) => ref === entry.ref || ref.startsWith(`${entry.ref}.`));
    if (item) return { kind: "manager", id: manager.id, item: item.name };
  }
  // The $ref can also be to a method of the manager
  return { kind: "manager", id: ref.split(".")[0] };
}

/**
 * Whether the selection is a link or a site of the robot. You click those for a quick look, and
 * don't edit them.
 */
export const onlyLookedAt = (selection: Selection) => selection?.kind === "link" || selection?.kind === "site";

/** The text before and after the first separator. The second is undefined without a separator. */
function splitAtFirst(text: string, separator: string): [string, string | undefined] {
  const position = text.indexOf(separator);
  if (position < 0) return [text, undefined];
  return [text.slice(0, position), text.slice(position + separator.length)];
}

/** The selection that this text names, like "manager:rewards" or "link:base". selectionHashItem writes it. */
function parseSelection(text: string): Selection | undefined {
  if (text === CLOSED) return null;
  const [kind, name] = splitAtFirst(text, ":");
  if (name === undefined) return undefined;
  switch (kind) {
    case "manager": {
      const [id, item] = splitAtFirst(name, "/");
      return item === undefined ? { kind, id } : { kind, id, item };
    }
    case "link":
    case "site":
    case "sensor":
    case "object":
      return { kind, name };
    // The URL can hold any text, so only accept a part that exists
    case "scene": {
      const part = SCENE_PARTS.find((known) => known === name);
      return part && { kind, part };
    }
    case "part": {
      const part = PART_IDS.find((known) => known === name);
      return part && { kind, part };
    }
    default:
      return undefined;
  }
}

/**
 * The selection in the URL, which is null if the panel was closed. Undefined if the URL has no item, or
 * is for another experiment, which it still is for a moment after you open this one.
 */
export function selectionFromHash(experimentId: string): Selection | undefined {
  const params = hashParams();
  const urlExperiment = params.get("experiment");
  return urlExperiment === experimentId ? parseSelection(params.get("item") ?? "") : undefined;
}

/** The URL's "item" for a selection, so a reload opens it again. parseSelection reads it back. */
export function selectionHashItem(selection: Selection): string {
  if (!selection) return CLOSED;
  if (selection.kind === "scene" || selection.kind === "part") return `${selection.kind}:${selection.part}`;
  if (selection.kind !== "manager") return `${selection.kind}:${selection.name}`;
  const manager = `manager:${selection.id}`;
  return selection.item ? `${manager}/${selection.item}` : manager;
}
