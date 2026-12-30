// The spec as lines of JSON, and which lines show what's selected
import type { SpecData } from "../shared/api";
import { isPlainObject } from "../shared/json";
import { itemParam } from "../shared/managers";
import type { ScenePart, Selection } from "./selection";

/** Where a value is in the spec, as keys and indexes */
type Path = (string | number)[];

const SCENE_PART_PATHS: Record<ScenePart, Path> = {
  robot: ["scene", "robot"],
  terrain: ["scene", "terrain"],
  camera: ["scene", "camera"],
  env: ["env"],
  simulation: ["scene", "sim"],
  training: ["training"],
  network: ["training", "cfg", "actor"],
  algorithm: ["training", "cfg", "algorithm"],
  runner: ["training", "cfg"],
  imports: ["imports"],
};

/** Where the selection is in the spec, or null if it has no place of its own there. */
export function pathOf(selection: Selection, spec: SpecData): Path | null {
  if (!selection) return null;
  switch (selection.kind) {
    case "manager": {
      const index = spec.managers.findIndex((manager) => manager.id === selection.id);
      if (index < 0) return null;
      const managerPath = ["managers", index];
      if (!selection.item) return managerPath;
      const param = itemParam(spec.managers[index], selection.item);
      return param ? [...managerPath, "args", param, selection.item] : managerPath;
    }
    case "sensor":
      return ["scene", "sensors", selection.name];
    case "object":
      return ["scene", "objects", selection.name];
    case "scene":
      return SCENE_PART_PATHS[selection.part];
    default:
      return null;
  }
}

/** The first and last line of a part of the JSON, counted from 0 */
interface LineRange {
  first: number;
  last: number;
}

/**
 * The lines of JSON.stringify(root, null, 2), and which of them the value at `target` takes up.
 * JSON.stringify can't say which lines a value is on, so this writes the lines itself.
 */
export function formatJson(root: unknown, target: Path | null): { lines: string[]; range: LineRange | null } {
  const lines: string[] = [];
  let range: LineRange | null = null;
  const isTarget = (path: Path) =>
    target !== null && path.length === target.length && path.every((step, depth) => step === target[depth]);

  // Writes one value. The prefix is its key, and the suffix is the comma after it.
  const write = (value: unknown, indent: string, prefix: string, suffix: string, path: Path) => {
    const first = lines.length;
    const childIndent = `${indent}  `;
    const isFilledList = Array.isArray(value) && value.length > 0;
    const isFilledObject = isPlainObject(value) && Object.keys(value).length > 0;

    if (isFilledList) {
      lines.push(`${indent}${prefix}[`);
      value.forEach((item, index) => {
        const comma = index < value.length - 1 ? "," : "";
        write(item, childIndent, "", comma, [...path, index]);
      });
      lines.push(`${indent}]${suffix}`);
    } else if (isFilledObject) {
      // JSON leaves out undefined values
      const entries = Object.entries(value).filter(([, child]) => child !== undefined);
      lines.push(`${indent}${prefix}{`);
      entries.forEach(([key, child], index) => {
        const comma = index < entries.length - 1 ? "," : "";
        write(child, childIndent, `${JSON.stringify(key)}: `, comma, [...path, key]);
      });
      lines.push(`${indent}}${suffix}`);
    } else {
      lines.push(`${indent}${prefix}${JSON.stringify(value ?? null)}${suffix}`);
    }

    const found = isTarget(path);
    if (found) range = { first, last: lines.length - 1 };
  };
  write(root, "", "", "", []);
  return { lines, range };
}

/** Lines cut out of the JSON, as JSON of their own: without their indent, key and last comma. */
export function standaloneJson(lines: string[]): string {
  const indentWidth = lines[0].length - lines[0].trimStart().length;
  const text = lines.map((line) => line.slice(indentWidth)).join("\n");
  return text.replace(/^"[^"]*": /, "").replace(/,$/, "");
}
