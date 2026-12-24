// The spec as JSON, read only: the file the builder writes, for reading top to bottom,
// copying out of, and checking what a form actually sets
import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import type { SpecData } from "./api";
import type { Selection } from "./RobotView";
import { itemParam } from "./spec";

interface JsonViewProps {
  spec: SpecData;
  /** Where the spec is saved, shown as the title */
  file: string;
  /** What's open in the builder, which is marked and scrolled to */
  selection: Selection;
  /** Whether the spec has edits that aren't saved, which this shows anyway */
  dirty: boolean;
  /** The line under it, in place of the builder's */
  note?: string;
  onClose: () => void;
}

type Path = (string | number)[];

/** Where in the spec what's selected is, as keys and indexes. */
function pathOf(selection: Selection, spec: SpecData): Path | null {
  if (!selection) return null;
  switch (selection.kind) {
    case "manager": {
      const index = spec.managers.findIndex((m) => m.id === selection.id);
      if (index < 0) return null;
      const param = selection.item ? itemParam(spec.managers[index], selection.item) : undefined;
      return param ? ["managers", index, "args", param, selection.item!] : ["managers", index];
    }
    case "sensor":
      return ["scene", "sensors", selection.name];
    case "scene":
      return {
        robot: ["scene", "robot"],
        terrain: ["scene", "terrain"],
        camera: ["scene", "camera"],
        simulation: ["env"],
        training: ["training"],
        imports: ["imports"],
      }[selection.part];
    default:
      return null;
  }
}

/**
 * JSON.stringify(value, null, 2), as lines, and which lines the value at ``target`` takes up.
 * Written out here rather than by JSON.stringify so the lines can be counted as they're made.
 */
function pretty(value: unknown, target: Path | null): { lines: string[]; range: [number, number] | null } {
  const lines: string[] = [];
  let range: [number, number] | null = null;
  const same = (path: Path) => target !== null && path.length === target.length && path.every((p, i) => p === target[i]);

  const write = (v: unknown, indent: string, prefix: string, suffix: string, path: Path) => {
    const start = lines.length;
    const inner = `${indent}  `;
    if (Array.isArray(v) && v.length) {
      lines.push(`${indent}${prefix}[`);
      v.forEach((item, i) => write(item, inner, "", i < v.length - 1 ? "," : "", [...path, i]));
      lines.push(`${indent}]${suffix}`);
    } else if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length) {
      const entries = Object.entries(v as Record<string, unknown>).filter(([, x]) => x !== undefined);
      lines.push(`${indent}${prefix}{`);
      entries.forEach(([k, x], i) => write(x, inner, `${JSON.stringify(k)}: `, i < entries.length - 1 ? "," : "", [...path, k]));
      lines.push(`${indent}}${suffix}`);
    } else {
      lines.push(`${indent}${prefix}${JSON.stringify(v ?? null)}${suffix}`);
    }
    if (same(path)) range = [start, lines.length - 1];
  };
  write(value, "", "", "", []);
  return { lines, range };
}

// A key, a string, a number or a literal, in the order they're tried
const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b/g;

/** One line, its keys, strings, numbers and literals told apart; the studio's own tags stand out. */
function Highlighted({ line }: { line: string }) {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const m of line.matchAll(TOKEN)) {
    const at = m.index ?? 0;
    if (at > last) parts.push(line.slice(last, at));
    if (m[1] && m[2]) {
      const tag = /^"\$(ref|fn|obj|tensor|code)"$/.test(m[1]);
      parts.push(
        <span key={at} className={tag ? "j-tag" : "j-key"}>
          {m[1]}
        </span>,
        m[2],
      );
    } else if (m[1]) parts.push(<span key={at} className="j-str">{m[1]}</span>);
    else if (m[3]) parts.push(<span key={at} className="j-num">{m[3]}</span>);
    else parts.push(<span key={at} className="j-lit">{m[4]}</span>);
    last = at + m[0].length;
  }
  parts.push(line.slice(last));
  return <>{parts}</>;
}

export function JsonView({ spec, file, selection, dirty, note, onClose }: JsonViewProps) {
  const target = pathOf(selection, spec);
  const { lines, range } = useMemo(() => pretty(spec, target), [spec, JSON.stringify(target)]);
  const [copied, setCopied] = useState<string | null>(null);
  const marked = useRef<HTMLDivElement>(null);

  // The marked part starts near the top, with a few lines above it for where it sits
  useEffect(() => {
    const line = marked.current;
    const body = line?.parentElement;
    if (line && body) body.scrollTop = line.offsetTop - body.offsetTop - 3 * line.offsetHeight;
  }, [range?.[0]]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      // So the builder, which listens on the window, doesn't also close its inspector
      event.preventDefault();
      onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onClose]);

  const copy = async (what: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(what);
    } catch {
      setCopied(`${what}-failed`);
    }
    setTimeout(() => setCopied(null), 1500);
  };
  // The selected part alone, at the indent it would have on its own
  const part = range ? lines.slice(range[0], range[1] + 1) : null;
  const partText = part
    ? (() => {
        const indent = part[0].match(/^\s*/)![0].length;
        return part
          .map((l) => l.slice(indent))
          .join("\n")
          .replace(/^"[^"]*": /, "")
          .replace(/,$/, "");
      })()
    : null;
  const partName = selection?.kind === "manager" ? (selection.item ?? selection.id) : target?.join(".");

  return (
    <div className="modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal json-view" role="dialog" aria-label={`${file} as JSON`}>
        <header className="modal-head">
          <h3>
            <span className="mono">{file}</span>
            {dirty && <span className="muted small"> · with unsaved edits</span>}
          </h3>
          <div className="json-actions">
            {partText && (
              <button className="button secondary" onClick={() => copy("part", partText)}>
                {copied === "part" ? "Copied" : copied === "part-failed" ? "Couldn't copy" : `Copy ${partName}`}
              </button>
            )}
            <button className="button secondary" onClick={() => copy("all", lines.join("\n") + "\n")}>
              {copied === "all" ? "Copied" : copied === "all-failed" ? "Couldn't copy" : "Copy all"}
            </button>
            <button className="icon-button" aria-label="Close" onClick={onClose}>
              ×
            </button>
          </div>
        </header>
        <div className="json-body" tabIndex={0}>
          {lines.map((line, i) => {
            const inside = range !== null && i >= range[0] && i <= range[1];
            return (
              <div
                key={i}
                ref={range && i === range[0] ? marked : undefined}
                className={`json-line${inside ? " marked" : ""}`}
              >
                <span className="json-no">{i + 1}</span>
                <span className="json-text">
                  <Highlighted line={line} />
                </span>
              </div>
            );
          })}
        </div>
        <p className="muted small json-foot">
          {note ??
            `Read only. The builder's forms write it; ${selection ? "what's open in the builder is marked." : "open something in the builder to mark it here."}`}
        </p>
      </div>
    </div>
  );
}
