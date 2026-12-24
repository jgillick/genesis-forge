// The spec as read-only JSON, the way the builder writes it to the file. You can read it, copy it,
// and check what a form sets.
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { Dialog } from "../shared/Dialog";
import type { SpecData } from "../shared/api";
import type { Selection } from "./selection";
import { isPlainObject, itemParam } from "../shared/spec";
import type { ScenePart } from "./selection";

// How many lines to show above the marked part when scrolling to it
const LINES_ABOVE_MARKED = 3;
// How long a copy button says "Copied"
const COPIED_MESSAGE_MS = 1500;

interface JsonViewProps {
  spec: SpecData;
  /** Where the spec is saved, shown as the title */
  file: string;
  /** What's open in the builder. Its lines are marked and scrolled to. */
  selection: Selection;
  /** Whether the spec has unsaved edits. The JSON includes them. */
  dirty: boolean;
  /** The note under the JSON, in place of the builder's */
  note?: string;
  onClose: () => void;
}

/** Where a value is in the spec, as keys and indexes */
type Path = (string | number)[];

const SCENE_PART_PATHS: Record<ScenePart, Path> = {
  robot: ["scene", "robot"],
  terrain: ["scene", "terrain"],
  camera: ["scene", "camera"],
  simulation: ["env"],
  training: ["training"],
  imports: ["imports"],
};

/** Where the selection is in the spec, or null if it has no place of its own there. */
function pathOf(selection: Selection, spec: SpecData): Path | null {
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
function formatJson(root: unknown, target: Path | null): { lines: string[]; range: LineRange | null } {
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
function standaloneJson(lines: string[]): string {
  const indentWidth = lines[0].length - lines[0].trimStart().length;
  const text = lines.map((line) => line.slice(indentWidth)).join("\n");
  return text.replace(/^"[^"]*": /, "").replace(/,$/, "");
}

// Matches a string and the colon after it if it's a key, or a number, or a literal
const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b/g;
// The keys that mark a value as the studio's own, like {"$ref": "actuators"}
const STUDIO_TAG = /^"\$(ref|fn|obj|tensor|code)"$/;

/** The CSS class that colors one match of TOKEN. */
function tokenClass([, quoted, colon, number]: RegExpMatchArray): string {
  if (quoted && colon) {
    const isStudioTag = STUDIO_TAG.test(quoted);
    return isStudioTag ? "j-tag" : "j-key";
  }
  if (quoted) return "j-str";
  return number ? "j-num" : "j-lit";
}

/** One line of JSON, with its keys, strings, numbers and literals in different colors. */
function HighlightedLine({ line }: { line: string }) {
  const parts: ReactNode[] = [];
  let end = 0;
  for (const match of line.matchAll(TOKEN)) {
    const start = match.index ?? 0;
    if (start > end) parts.push(line.slice(end, start));
    const [token, quoted, colon] = match;
    parts.push(
      <span key={start} className={tokenClass(match)}>
        {quoted ?? token}
      </span>,
    );
    if (colon) parts.push(colon);
    end = start + token.length;
  }
  parts.push(line.slice(end));
  return <>{parts}</>;
}

/** The two things you can copy: the selected part, or the whole spec */
type CopyTarget = "part" | "all";

export function JsonView({ spec, file, selection, dirty, note, onClose }: JsonViewProps) {
  const target = pathOf(selection, spec);
  // Compare the path as JSON, because every render makes a new list
  const targetJson = JSON.stringify(target);
  const { lines, range } = useMemo(() => formatJson(spec, JSON.parse(targetJson)), [spec, targetJson]);
  const [copied, setCopied] = useState<{ target: CopyTarget; worked: boolean } | null>(null);

  // Scroll to the marked part, with a few lines above it to show where it is
  const firstMarkedLine = useRef<HTMLDivElement>(null);
  const firstMarked = range?.first;
  useEffect(() => {
    const line = firstMarkedLine.current;
    const body = line?.parentElement;
    if (line && body) body.scrollTop = line.offsetTop - body.offsetTop - LINES_ABOVE_MARKED * line.offsetHeight;
  }, [firstMarked]);

  const copy = async (copyTarget: CopyTarget, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied({ target: copyTarget, worked: true });
    } catch {
      setCopied({ target: copyTarget, worked: false });
    }
    setTimeout(() => setCopied(null), COPIED_MESSAGE_MS);
  };
  const copyLabel = (copyTarget: CopyTarget, label: string) => {
    if (copied?.target !== copyTarget) return label;
    return copied.worked ? "Copied" : "Couldn't copy";
  };

  const partText = range && standaloneJson(lines.slice(range.first, range.last + 1));
  const partName = selection?.kind === "manager" ? (selection.item ?? selection.id) : target?.join(".");
  const markedNote = selection
    ? "what's open in the builder is marked."
    : "open something in the builder to mark it here.";

  return (
    <Dialog label={`${file} as JSON`} className="json-view" onClose={onClose} closeOnBackdrop>
      <header className="modal-head">
        <h3>
          <span className="mono">{file}</span>
          {dirty && <span className="muted small"> · with unsaved edits</span>}
        </h3>
        <div className="json-actions">
          {partText && (
            <button className="button secondary" onClick={() => copy("part", partText)}>
              {copyLabel("part", `Copy ${partName}`)}
            </button>
          )}
          <button className="button secondary" onClick={() => copy("all", lines.join("\n") + "\n")}>
            {copyLabel("all", "Copy all")}
          </button>
          <button className="icon-button" aria-label="Close" onClick={onClose}>
            ×
          </button>
        </div>
      </header>
      <div className="json-body" role="region" aria-label="The JSON" tabIndex={0}>
        {lines.map((line, index) => {
          const isMarked = range !== null && index >= range.first && index <= range.last;
          return (
            <div
              key={index}
              ref={index === range?.first ? firstMarkedLine : undefined}
              className={`json-line${isMarked ? " marked" : ""}`}
            >
              <span className="json-no">{index + 1}</span>
              <span className="json-text">
                <HighlightedLine line={line} />
              </span>
            </div>
          );
        })}
      </div>
      <p className="muted small json-foot">{note ?? `Read only. The builder's forms write it; ${markedNote}`}</p>
    </Dialog>
  );
}
