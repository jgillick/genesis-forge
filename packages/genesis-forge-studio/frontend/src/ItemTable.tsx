// A manager's items, like its rewards, as a table that fills the middle of the page: one row
// each, to read and compare, with the selected one edited in the inspector beside it
import { KeyboardEvent, ReactNode, useContext, useMemo, useState } from "react";
import type { Schema } from "./api";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { itemFunction, newItem } from "./items";
import { FnPicker } from "./FnPicker";
import { aboutOf, humanize, isPlainObject, tagOf } from "./spec";
import { FUNCTION_KINDS } from "./templates";
import { PageTitle } from "./PageTitle";

// Item settings past this many are left to the inspector, so the table stays readable
const SETTING_COLUMNS = 3;
// Keys that aren't settings of their own: the function, and what has a column or a group
const NOT_COLUMNS = new Set([
  "fn",
  "params",
  "weight",
  "time_out",
  "description",
  "units",
  "interval_range_s",
  "duration_range_s",
]);

interface ItemTableProps {
  /** What the page is, like "Rewards" */
  title: string;
  /** The manager's id and class, in small text beside the title */
  managerId: string;
  managerClass: string;
  /** The schema of one item */
  item: Schema;
  value: unknown;
  /** Where the server reports the items' problems, like "managers[4] (rewards).cfg" */
  path: string;
  selected: string | null;
  onSelect: (key: string | null) => void;
  onChange: (items: Record<string, unknown>) => void;
  /**
   * For observations: each item's size from the last build check, or null where it's
   * unknown, because the item is new or changed since
   */
  sizes?: Record<string, number | null>;
  /** How many steps of observations the policy sees at once */
  history?: number;
  /** Runs the build check, to learn the sizes */
  onCheck?: () => void;
  checking?: boolean;
  /** For events: how long an episode lasts, for the example timeline */
  episodeSec?: number | null;
  switcher?: ReactNode;
  /**
   * Where a manager's items are in more than one argument, like an event manager's on_reset
   * and on_interval: this table's section of the page, which only the first under the title
   */
  section?: {
    title: string;
    first: boolean;
    /** How many items the manager has in all its sections */
    total: number;
  };
}

export function ItemTable({
  title,
  managerId,
  managerClass,
  item,
  value,
  path,
  selected,
  onSelect,
  onChange,
  sizes,
  history = 1,
  onCheck,
  checking,
  episodeSec,
  switcher,
  section,
}: ItemTableProps) {
  const { registry, targets, problems, code } = useContext(FormContext);
  const items = isPlainObject(value) ? value : {};
  const keys = Object.keys(items);
  const category = item.properties?.fn?.["x-fn"] ?? "any";
  const noun = FUNCTION_KINDS[category]?.noun ?? "item";
  const weighted = Boolean(item.properties?.weight);
  const isTimeout = (key: string) => isPlainObject(items[key]) && items[key].time_out === true;
  // An event's timing is its own setting, read as a sentence rather than two ranges
  const timed = Boolean(item.properties?.interval_range_s);
  const known = sizes ? keys.map((k) => sizes[k]).filter((n): n is number => n != null) : [];
  const total = known.length === keys.length ? known.reduce((a, b) => a + b, 0) : null;

  // A column for each of the items' own settings that one of them sets, like an observation's noise
  const columns = Object.keys(item.properties ?? {})
    .filter((k) => !NOT_COLUMNS.has(k) && keys.some((key) => isPlainObject(items[key]) && k in items[key]))
    .slice(0, SETTING_COLUMNS);

  // A termination's time_out flag says whether it ends the episode as a timeout or a failure.
  // Show the two as separate groups.
  const groups = item.properties?.time_out
    ? [
        { title: "Failures", add: "a termination", keys: keys.filter((k) => !isTimeout(k)), extra: {} },
        { title: "Timeouts", add: "a timeout", keys: keys.filter(isTimeout), extra: { time_out: true } },
      ]
    : [{ title: null, add: `${/^[aeiou]/.test(noun) ? "an" : "a"} ${noun}`, keys, extra: {} }];
  // In the order the rows are shown, for stepping through them
  const ordered = groups.flatMap((g) => g.keys);

  const add = (fn: string, extra: Record<string, unknown>) => {
    const [key, added] = newItem(keys, item, fn, extra, registry, targets);
    onChange({ ...items, [key]: added });
    onSelect(key);
  };
  const pickToAdd = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) return add(choice, extra);
    const kind = FUNCTION_KINDS[category];
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: (fn) => add(fn, extra) });
  };
  const remove = (key: string) => {
    const { [key]: _, ...rest } = items;
    onChange(rest);
    if (selected === key) onSelect(null);
  };

  // ↑ and ↓ step through the rows, with the inspector following
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    if ((e.target as HTMLElement).closest("select, input")) return;
    e.preventDefault();
    const at = selected ? ordered.indexOf(selected) : -1;
    const next = e.key === "ArrowDown" ? Math.min(at + 1, ordered.length - 1) : Math.max(at - 1, 0);
    if (ordered[next]) onSelect(ordered[next]);
  };

  const row = (key: string) => {
    const term = isPlainObject(items[key]) ? items[key] : {};
    const { fn, short, summary } = itemFunction(term);
    const module = fn.includes(".") ? fn.slice(0, fn.lastIndexOf(".")) : "";
    const yours = Boolean(code?.modules.includes(module));
    const isCode = isPlainObject(term.fn) && tagOf(term.fn) === "$code";
    // What it does is its docstring's first sentence
    const doc = registry?.functions[fn]?.doc ?? "";
    const about = isCode ? "Python the builder can't edit" : aboutOf(doc);
    const bad = problems.some((p) => p.where.startsWith(`${path}.${key}`));
    const weight = typeof term.weight === "number" ? term.weight : null;
    return (
      <tr
        key={key}
        className={key === selected ? "selected" : undefined}
        onClick={() => onSelect(key)}
        aria-selected={key === selected}
      >
        <td className="item-name">
          <span className="item-key">
            {key}
            {bad && <span className="dot status-failed" title="Has problems" />}
          </span>
          {short && short !== key && <span className="item-fn">{short}</span>}
          {yours && (
            <span className="badge yours" title={`Your function, in ${module}.py`}>
              yours
            </span>
          )}
          {/* Where there's no room for its column, what it does goes under its name */}
          {about && <span className="item-about-folded">{about}</span>}
        </td>
        <td className="item-about">
          {about || <span className="muted">{fn ? fn : "No function yet"}</span>}
          {summary && <span className="item-args">{summary}</span>}
        </td>
        {sizes && (
          <td className="item-size">
            {sizes[key] != null ? (
              sizes[key]
            ) : (
              <span className="faint" title="Check the build to learn it">
                ?
              </span>
            )}
          </td>
        )}
        {timed && <td className="item-when">{when(term)}</td>}
        {columns.map((c) => (
          <td key={c} className="item-setting">
            {c in term ? itemSettingText(term[c]) : <span className="faint">—</span>}
          </td>
        ))}
        {weighted && (
          <td className={`item-weight${weight == null ? "" : weight < 0 ? " penalty" : " reward"}`}>
            {weight == null ? "—" : Number(weight.toPrecision(4))}
          </td>
        )}
        <td className="item-remove">
          <button
            className="icon-button"
            title={`Remove ${key}`}
            onClick={(e) => {
              e.stopPropagation();
              remove(key);
            }}
          >
            ×
          </button>
        </td>
      </tr>
    );
  };

  const adders = (
    <div className="item-adds">
      {groups.map((g) => (
        <FnPicker
          key={g.add}
          className="add-item"
          category={category}
          placeholder={`+ Add ${g.add}…`}
          onPick={(fn) => pickToAdd(fn, g.extra)}
        />
      ))}
    </div>
  );

  const width = 3 + columns.length + (weighted ? 1 : 0) + (sizes ? 1 : 0) + (timed ? 1 : 0);
  return (
    <div className="item-page">
      {(!section || section.first) && (
        <header className="item-page-head">
          <PageTitle
            title={title}
            count={
              section
                ? String(section.total)
                : sizes && total != null
                  ? `${total * history} values`
                  : String(keys.length)
            }
            managerId={managerId}
            managerClass={managerClass}
            selected={!selected}
            onSettings={() => onSelect(null)}
            switcher={switcher}
          />
          {!section && adders}
        </header>
      )}
      {section && (
        <header className="item-section-head">
          <h3 className="item-section-title">
            {section.title} <span className="faint">{keys.length}</span>
          </h3>
          {adders}
        </header>
      )}
      {sizes && keys.length > 0 && (
        <SizeBar
          keys={keys}
          sizes={sizes}
          history={history}
          selected={selected}
          onSelect={onSelect}
          onCheck={onCheck}
          checking={checking}
        />
      )}
      {keys.length ? (
        <table className="item-table" role="grid" tabIndex={0} aria-label={title} onKeyDown={onKeyDown}>
          <thead>
            <tr>
              <th>Name</th>
              <th className="item-about">What it does</th>
              {sizes && <th className="item-size">Size</th>}
              {timed && <th>When</th>}
              {columns.map((c) => (
                <th key={c}>{humanize(c)}</th>
              ))}
              {weighted && <th className="item-weight">Weight</th>}
              <th aria-label="Remove" />
            </tr>
          </thead>
          {groups.map((g) => (
            <tbody key={g.add}>
              {g.title && (
                <tr className="item-group">
                  <td colSpan={width}>
                    {g.title} <span className="faint">{g.keys.length}</span>
                  </td>
                </tr>
              )}
              {g.keys.map(row)}
            </tbody>
          ))}
        </table>
      ) : (
        <p className="muted item-empty">No {noun}s yet. Add one from the list above.</p>
      )}
      {timed && keys.length > 0 && (
        <Timeline items={items} episodeSec={episodeSec ?? null} selected={selected} onSelect={onSelect} />
      )}
    </div>
  );
}

/**
 * Where each observation sits in what the policy is given, as a bar of segments sized by how
 * many values each adds, which is what has to line up with a policy trained before.
 */
function SizeBar({
  keys,
  sizes,
  history,
  selected,
  onSelect,
  onCheck,
  checking,
}: {
  keys: string[];
  sizes: Record<string, number | null>;
  history: number;
  selected: string | null;
  onSelect: (key: string) => void;
  onCheck?: () => void;
  checking?: boolean;
}) {
  const unknown = keys.filter((k) => sizes[k] == null);
  // Offsets are only certain up to the first item whose size isn't known
  let offset: number | null = 0;
  return (
    <div className="size-bar-wrap">
      <div className="size-bar" role="group" aria-label="Where each observation sits">
        {keys.map((k) => {
          const size = sizes[k];
          const start = offset;
          offset = offset != null && size != null ? offset + size : null;
          const span =
            start != null && size != null
              ? size === 1
                ? `value ${start}`
                : `values ${start}–${start + size - 1}`
              : "size unknown";
          return (
            <button
              key={k}
              className={`size-seg${k === selected ? " selected" : ""}${size == null ? " unknown" : ""}`}
              style={{ flexGrow: size ?? 1 }}
              title={`${k}: ${span}`}
              onClick={() => onSelect(k)}
            >
              <span>{k}</span>
            </button>
          );
        })}
      </div>
      <p className="muted small size-note">
        {history > 1 && <>The policy sees the last {history} steps of these, one after another. </>}
        {unknown.length > 0 && (
          <>
            {unknown.length === keys.length
              ? "Sizes come from building it. "
              : `${unknown.join(", ")} changed since the last build check. `}
            {onCheck && (
              <button className="link" onClick={onCheck} disabled={checking}>
                {checking ? "Building…" : "Check build"}
              </button>
            )}
          </>
        )}
      </p>
    </div>
  );
}

/** An event's timing as a sentence, like "every 4–8 s, for 0.1–0.3 s". */
function when(term: Record<string, unknown>) {
  const interval = term.interval_range_s;
  if (interval == null) return <span className="faint">on trigger</span>;
  const duration = term.duration_range_s;
  if (ends(interval)?.[1] === 0 && duration == null) return <>every step</>;
  return (
    <>
      every {itemSettingText(interval)} s{duration != null && <>, for {itemSettingText(duration)} s</>}
    </>
  );
}

/** A time range's two ends; a single number is both. */
function ends(value: unknown): [number, number] | null {
  if (typeof value === "number") return [value, value];
  if (Array.isArray(value) && value.length === 2 && value.every((n) => typeof n === "number"))
    return value as [number, number];
  return null;
}

// The example episode's length when episodes have no limit
const OPEN_EPISODE_SEC = 20;

/**
 * One example episode: when each event happens, drawn from its ranges the way the event manager
 * draws them, so how often they overlap and how much of an episode they fill can be seen.
 */
function Timeline({
  items,
  episodeSec,
  selected,
  onSelect,
}: {
  items: Record<string, unknown>;
  episodeSec: number | null;
  selected: string | null;
  onSelect: (key: string) => void;
}) {
  const length = episodeSec ?? OPEN_EPISODE_SEC;
  const [seed, setSeed] = useState(1);
  const timed = Object.entries(items).filter(([, v]) => isPlainObject(v) && ends(v.interval_range_s));
  const lanes = useMemo(() => {
    // A small random number generator that gives the same numbers for the same seed, so the
    // example only changes when asked to or when the events do
    let state = seed * 2654435761;
    const random = () => {
      state = (state * 1103515245 + 12345) % 2147483648;
      return state / 2147483648;
    };
    const draw = ([low, high]: [number, number]) => low + random() * (high - low);
    return timed.map(([key, v]) => {
      const term = v as Record<string, unknown>;
      const interval = ends(term.interval_range_s)!;
      const duration = ends(term.duration_range_s);
      // With no wait it happens every step, which is a solid line rather than marks
      if (interval[1] <= 0 && !duration) return { key, spans: [[0, length]] as [number, number][], everyStep: true };
      const spans: [number, number][] = [];
      // Each wait is counted from the reset or the end of the event before
      let t = draw(interval);
      while (t < length && spans.length < 200) {
        const lasts = duration ? draw(duration) : 0;
        spans.push([t, Math.min(t + lasts, length)]);
        t += lasts + Math.max(draw(interval), 0.01);
      }
      return { key, spans, everyStep: false };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seed, length, JSON.stringify(timed)]);
  if (!lanes.length) return null;
  const at = (t: number) => `${(t / length) * 100}%`;
  return (
    <section className="timeline">
      <header className="timeline-head">
        <span>
          One example episode
          {episodeSec == null && (
            <span className="muted"> (episodes have no limit, so {OPEN_EPISODE_SEC} s of one)</span>
          )}
        </span>
        <button className="link" onClick={() => setSeed(seed + 1)}>
          Another
        </button>
      </header>
      {lanes.map(({ key, spans, everyStep }) => (
        <button
          key={key}
          className={`timeline-lane${key === selected ? " selected" : ""}`}
          onClick={() => onSelect(key)}
        >
          <span className="timeline-name">{key}</span>
          <span className="timeline-track">
            {spans.map(([start, end], i) => (
              <span
                key={i}
                className={`timeline-mark${end > start ? " lasting" : ""}`}
                style={{ left: at(start), width: end > start ? `max(3px, ${at(end - start)})` : undefined }}
                title={end > start ? `${start.toFixed(1)}–${end.toFixed(1)} s` : `${start.toFixed(1)} s`}
              />
            ))}
          </span>
          <span className="timeline-count muted">{everyStep ? "all" : `${spans.length}×`}</span>
        </button>
      ))}
      <div className="timeline-axis">
        <span>0 s</span>
        <span>{length} s</span>
      </div>
    </section>
  );
}

/** A setting in a few characters, like "0.1" or "0.5 – 1.2". */
function itemSettingText(value: unknown): string {
  const num = (v: unknown) => (typeof v === "number" ? String(Number(v.toPrecision(3))) : JSON.stringify(v));
  if (value === null) return "none";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") return num(value);
  if (typeof value === "string") return value;
  if (Array.isArray(value))
    return value.length === 2 ? `${num(value[0])} – ${num(value[1])}` : value.map(num).join(", ");
  if (isPlainObject(value)) {
    if (tagOf(value) === "$ref") return `→ ${String(value.$ref)}`;
    if (tagOf(value) === "$obj" && isPlainObject(value.args)) return Object.values(value.args).map(num).join(" ± ");
  }
  return "…";
}
