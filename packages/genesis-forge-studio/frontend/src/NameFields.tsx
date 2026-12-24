// Fields that name the robot's joints or links, picked from its own rather than typed
import { useContext, useEffect, useState } from "react";
import type { Schema } from "./api";
import { FormContext, pointing } from "./formContext";
import { NoisyNumber, NumberInput, RangeInput, RenameInput } from "./inputs";
import { exactPattern, fullMatch, groupPatterns, isPlainObject, tagOf } from "./spec";

/** What each line of per-joint values holds. */
type Cell = "noisy" | "number" | "range";

/**
 * Which way a number that can have noise is asked for: alone, as kp might be, or per joint as
 * well, for a dict from joint names or patterns to values. Null for any other schema.
 */
export function perNameShape(schema: Schema): { cell: Cell; perName: boolean } | null {
  const variants = (schema.anyOf ?? []).filter((v) => v.type !== "null");
  const has = (test: (v: Schema) => boolean) => variants.some(test);
  const isRange = (v: Schema | undefined) =>
    v?.type === "array" && v.prefixItems?.length === 2 && v.prefixItems.every((i) => i.type === "number");
  const perName = variants.find((v) => v.type === "object" && !v.properties);
  const rest = variants.filter((v) => v !== perName);
  if (has((v) => v.type === "number") && has((v) => v["x-obj"] === "NoisyValue")) {
    if (rest.some((v) => v.type !== "number" && v["x-obj"] !== "NoisyValue")) return null;
    return { cell: "noisy", perName: Boolean(perName) };
  }
  // A dict alongside it, of the same kind of value, is one per joint
  if (!perName || rest.length !== 1) return null;
  const item = typeof perName.additionalProperties === "object" ? perName.additionalProperties : undefined;
  if (rest[0].type === "number" && item?.type === "number") return { cell: "number", perName: true };
  if (isRange(rest[0]) && isRange(item)) return { cell: "range", perName: true };
  return null;
}

/**
 * A value for every joint, or one per joint name or pattern: a number, which can have noise, or
 * a range. One value alone applies to every joint; adding a line makes them per name.
 */
export function PerNameValues({
  cell,
  value,
  onChange,
}: {
  cell: Cell;
  value: unknown;
  onChange: (v: unknown) => void;
}) {
  const { names, pointAt } = useContext(FormContext);
  const joints = names?.joint ?? [];
  const perName = isPlainObject(value) && tagOf(value) === null;
  const rows: [string | null, unknown][] = perName
    ? Object.entries(value)
    : [[null, value ?? (cell === "range" ? [-1, 1] : 0)]];
  const write = (next: [string | null, unknown][]) => {
    if (next.length === 1 && next[0][0] === null) return onChange(next[0][1]);
    onChange(Object.fromEntries(next.map(([k, v]) => [k ?? ".*", v])));
  };
  const add = (pattern: string) => {
    if (rows.some(([k]) => k === pattern)) return;
    const last = rows[rows.length - 1]?.[1];
    // A new line starts with the last one's value, which is most often close
    write([
      ...rows,
      [pattern, last === undefined || last === null ? (cell === "range" ? [-1, 1] : 0) : structuredClone(last)],
    ]);
  };

  return (
    <div className="per-name">
      {rows.map(([key, v], i) => (
        <div
          key={key ?? "*"}
          className="per-name-row"
          {...pointing(pointAt, { kind: "joint", patterns: [key ?? ".*"] })}
        >
          {key === null ? (
            <span className="per-name-all">every joint</span>
          ) : (
            <span className="per-name-key" title={matchTitle(key, joints)}>
              <RenameInput
                value={key}
                onRename={(to) => {
                  if (rows.some(([k]) => k === to)) return `'${to}' is already here.`;
                  write(rows.map(([k, old]) => [k === key ? to : k, old]));
                  return null;
                }}
              />
              {joints.length > 0 && (
                <span className="match-count">{joints.filter((j) => fullMatch(key, j)).length}</span>
              )}
            </span>
          )}
          <CellInput
            cell={cell}
            value={v}
            onChange={(next) => write(rows.map(([k, old], j) => [k, j === i ? next : old]))}
          />
          {rows.length > 1 && (
            <button
              className="icon-button"
              title="Remove this line"
              onClick={() => write(rows.filter((_, j) => j !== i))}
            >
              ×
            </button>
          )}
        </div>
      ))}
      <NamePicker
        kind="joint"
        names={joints}
        taken={rows.map(([k]) => k ?? ".*")}
        onPick={add}
        title="Set it for a joint or group"
      />
    </div>
  );
}

function CellInput({ cell, value, onChange }: { cell: Cell; value: unknown; onChange: (v: unknown) => void }) {
  if (cell === "range") return <RangeInput value={value} onChange={onChange} />;
  if (cell === "number") return <NumberInput value={value} onChange={onChange} />;
  return <NoisyNumber value={value} onChange={onChange} />;
}

const matchTitle = (pattern: string, names: string[]) => {
  const matched = names.filter((n) => fullMatch(pattern, n));
  return matched.length ? `Matches ${matched.join(", ")}` : names.length ? "Matches nothing" : "";
};

/** A list of joint or link names, or patterns for them, picked from the robot's. */
export function NamesField({
  kind,
  value,
  onChange,
  nullable,
}: {
  kind: "joint" | "link";
  value: unknown;
  onChange: (v: unknown) => void;
  nullable: boolean;
}) {
  const { names, pointAt } = useContext(FormContext);
  const all = names?.[kind] ?? [];
  const patterns =
    typeof value === "string"
      ? [value]
      : Array.isArray(value)
        ? value.filter((v): v is string => typeof v === "string")
        : [];
  const set = (next: string[]) => onChange(next.length || !nullable ? next : null);
  const covered = all.filter((n) => patterns.some((p) => fullMatch(p, n)));

  return (
    <div className="names-field" {...pointing(pointAt, { kind, patterns })}>
      <div className="chips">
        {patterns.map((p) => (
          <span
            key={p}
            className="chip"
            title={matchTitle(p, all)}
            onMouseEnter={() => pointAt?.("hover", { kind, patterns: [p] })}
            // The pointer is still over the field, so show all of the field's names again
            onMouseLeave={() => pointAt?.("hover", { kind, patterns })}
          >
            <span className="mono">{p === ".*" ? `every ${kind}` : p}</span>
            {all.length > 0 && <span className="match-count">{all.filter((n) => fullMatch(p, n)).length}</span>}
            <button aria-label={`Remove ${p}`} onClick={() => set(patterns.filter((q) => q !== p))}>
              ×
            </button>
          </span>
        ))}
        <NamePicker
          kind={kind}
          names={all}
          taken={patterns}
          covered={covered}
          onPick={(p) => set([...patterns, p])}
          title={`Add ${kind}s`}
        />
      </div>
      {all.length > 0 && (
        <p className="muted small">
          {covered.length === all.length ? `All ${all.length} ${kind}s` : `${covered.length} of ${all.length} ${kind}s`}
          {covered.length > 0 && covered.length < all.length && `: ${covered.join(", ")}`}
        </p>
      )}
    </div>
  );
}

/**
 * The links a URDF keeps apart instead of merging into their parents, like an IMU's mount.
 * They're exact names, not patterns, picked from the links on fixed joints. Each stays in
 * the list once kept, sorted by name so it doesn't move as it's ticked.
 */
export function KeptLinksField({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const { names } = useContext(FormContext);
  const kept = Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
  const all = [...new Set([...kept, ...(names?.merged ?? [])])].sort();
  if (!all.length)
    return (
      <p className="muted small">
        {names ? "None of its links are merged into others." : "The robot hasn't loaded yet."}
      </p>
    );
  return (
    <div className="kept-links">
      {all.map((name) => (
        <label key={name} className="toggle">
          <input
            type="checkbox"
            checked={kept.includes(name)}
            onChange={(e) => onChange(e.target.checked ? [...kept, name] : kept.filter((n) => n !== name))}
          />
          <span className="mono">{name}</span>
        </label>
      ))}
    </div>
  );
}

/**
 * Picking a joint or link: a + that opens a typeahead over every one, the groups they fall
 * into like every hip, and each by name. What's typed can be added as a pattern of its own.
 */
function NamePicker({
  kind,
  names,
  taken,
  covered = [],
  onPick,
  title,
}: {
  kind: "joint" | "link";
  names: string[];
  taken: string[];
  covered?: string[];
  onPick: (pattern: string) => void;
  title: string;
}) {
  const { pointAt } = useContext(FormContext);
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [active, setActive] = useState(0);

  const options: { pattern: string; label: string; note?: string }[] = [
    ...(taken.includes(".*")
      ? []
      : [{ pattern: ".*", label: `Every ${kind}`, note: names.length ? `${names.length}` : undefined }]),
    ...groupPatterns(names)
      .filter((g) => !taken.includes(g.pattern))
      .map((g) => ({ pattern: g.pattern, label: g.pattern, note: `${g.count}` })),
    ...names
      .filter((n) => !covered.includes(n) && !taken.includes(exactPattern(n)))
      .map((n) => ({ pattern: exactPattern(n), label: n })),
  ];
  const query = draft.trim();
  const shown = query
    ? options.filter((o) => `${o.label} ${o.pattern}`.toLowerCase().includes(query.toLowerCase()))
    : options;
  // What's typed is a pattern too, offered last so a suggestion is what Enter takes
  const choices =
    query && !taken.includes(query) && !shown.some((o) => o.pattern === query)
      ? [
          ...shown,
          {
            pattern: query,
            label: query,
            note: names.length ? `${names.filter((n) => fullMatch(query, n)).length}` : undefined,
            typed: true,
          },
        ]
      : shown;
  const current = choices[Math.min(active, choices.length - 1)];

  // The robot shows the joints of the choice Enter would take
  useEffect(() => {
    if (open) pointAt?.("focus", current ? { kind, patterns: [current.pattern] } : null);
  }, [open, current?.pattern]); // eslint-disable-line react-hooks/exhaustive-deps

  const close = () => {
    setOpen(false);
    setDraft("");
    setActive(0);
    pointAt?.("focus", null);
    pointAt?.("hover", null);
  };
  const pick = (pattern: string) => {
    onPick(pattern);
    close();
  };

  if (!open) {
    return (
      <button className="icon-button add-name" title={title} aria-label={title} onClick={() => setOpen(true)}>
        +
      </button>
    );
  }
  return (
    // Its focus is its own: the field around it would point at all of its names instead
    <div className="name-picker" onFocus={(e) => e.stopPropagation()} onBlur={(e) => e.stopPropagation()}>
      <input
        className="input mono"
        autoFocus
        placeholder={`A ${kind}, a group or a pattern`}
        title="Pick one, or type a regular expression, matched against the whole name"
        value={draft}
        onChange={(e) => {
          setDraft(e.target.value);
          setActive(0);
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") setActive((i) => Math.min(i + 1, choices.length - 1));
          else if (e.key === "ArrowUp") setActive((i) => Math.max(i - 1, 0));
          else if (e.key === "Enter" && current) pick(current.pattern);
          else if (e.key === "Escape") close();
          else return;
          e.preventDefault();
        }}
        // Close without adding the typed text. You may have typed it only to see which names match.
        onBlur={close}
      />
      {choices.length > 0 && (
        <ul className="typeahead" role="listbox">
          {choices.map((o) => (
            <li
              key={o.pattern}
              role="option"
              aria-selected={o === current}
              className={o === current ? "active" : undefined}
              // Picked before the input's blur closes the list
              onMouseDown={(e) => {
                e.preventDefault();
                pick(o.pattern);
              }}
              onMouseEnter={() => pointAt?.("hover", { kind, patterns: [o.pattern] })}
              onMouseLeave={() => pointAt?.("hover", null)}
            >
              <span className="mono">{"typed" in o ? `Add pattern ${o.label}` : o.label}</span>
              {o.note !== undefined && <span className="match-count">{o.note}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
