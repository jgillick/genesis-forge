// What the builder has selected: found from where a problem is, and kept in the URL
import type { SpecData } from "./api";
import { hashParams } from "./nav";
import type { Selection } from "./RobotView";
import { isPlainObject } from "./spec";

const SCENE_PARTS = ["robot", "terrain", "camera", "simulation", "training", "imports"] as const;
export type ScenePart = (typeof SCENE_PARTS)[number];

/** What to show for a problem, from where the server says it is. */
export function selectionFor(where: string, spec: SpecData): Selection {
  const manager = /^managers\[(\d+)\][^.]*(?:\.([^.]+)\.([^.]+))?/.exec(where);
  if (manager) {
    const m = spec.managers[Number(manager[1])];
    if (!m) return null;
    // Within one of its items, like "managers[4] (rewards).cfg.height.fn", it's the item
    const [, , param, key] = manager;
    const items = param ? m.args[param] : undefined;
    const isItem = isPlainObject(items) && isPlainObject(items[key]) && "fn" in items[key];
    return isItem ? { kind: "manager", id: m.id, item: key } : { kind: "manager", id: m.id };
  }
  const sensor = /^scene\.sensors\.([^.]+)/.exec(where);
  if (sensor) return { kind: "sensor", name: sensor[1] };
  const object = /^scene\.objects\.([^.[]+)/.exec(where);
  if (object) return { kind: "object", name: object[1] };
  if (where.startsWith("scene.terrain")) return { kind: "scene", part: "terrain" };
  if (where.startsWith("scene.camera")) return { kind: "scene", part: "camera" };
  if (where.startsWith("scene.robot")) return { kind: "scene", part: "robot" };
  if (where.startsWith("training")) return { kind: "scene", part: "training" };
  if (where === "imports") return { kind: "scene", part: "imports" };
  return { kind: "scene", part: "simulation" };
}

/**
 * Whether what's selected is a part of the robot, a link or a site, which is looked at on the way
 * to something else rather than edited.
 */
export const onlyLookedAt = (selection: Selection) => selection?.kind === "link" || selection?.kind === "site";

/** Whether what's selected is on the robot or around it, and so wants the 3D view large. */
export const onTheRobot = (selection: Selection) =>
  !selection ||
  selection.kind === "link" ||
  selection.kind === "site" ||
  selection.kind === "sensor" ||
  selection.kind === "object" ||
  (selection.kind === "scene" && ["robot", "terrain", "camera"].includes(selection.part));

/**
 * The selection a URL's "item" names, like "manager:rewards" or "link:base", while the URL is
 * the experiment's. A spec just opened can read the URL before it's moved off the last one,
 * whose item isn't in this spec.
 */
export function selectionFromHash(experimentId: string): Selection | undefined {
  const params = hashParams();
  if (params.get("experiment") !== experimentId) return undefined;
  const item = params.get("item");
  const cut = item?.indexOf(":") ?? -1;
  if (!item || cut < 0) return undefined;
  const [kind, name] = [item.slice(0, cut), item.slice(cut + 1)];
  if (kind === "manager") {
    const cut = name.indexOf("/");
    return cut < 0 ? { kind, id: name } : { kind, id: name.slice(0, cut), item: name.slice(cut + 1) };
  }
  if (kind === "link" || kind === "site" || kind === "sensor" || kind === "object") return { kind, name };
  if (kind === "scene") {
    // The URL can say anything, so only accept a part there is
    const part = SCENE_PARTS.find((known) => known === name);
    return part && { kind, part };
  }
  return undefined;
}

/** What a URL's "item" names the selection as, so a reload opens it again: the reverse of selectionFromHash. */
export function selectionHashItem(selection: Selection): string | null {
  if (!selection) return null;
  if (selection.kind === "manager") return `manager:${selection.id}${selection.item ? `/${selection.item}` : ""}`;
  if (selection.kind === "scene") return `scene:${selection.part}`;
  return `${selection.kind}:${selection.name}`;
}
