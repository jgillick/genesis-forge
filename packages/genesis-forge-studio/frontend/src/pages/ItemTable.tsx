// A table of a manager's items, like its rewards, in the middle of the page. The inspector beside
// it edits the selected item.
import { KeyboardEvent, ReactNode, useContext, useMemo, useState } from "react";
import type { Schema } from "../shared/api";
import { FormContext, WRITE_YOUR_OWN } from "../forms/formContext";
import { itemFunction, newItem } from "./items";
import { FnPicker } from "../forms/FnPicker";
import { aboutOf, humanize, isPlainObject, tagOf } from "../shared/spec";
import { FUNCTION_KINDS } from "../code/templates";
import { PageTitle } from "../builder/PageTitle";

// Only this many settings get a column, so the table stays readable. The inspector shows them all.
const MAX_SETTING_COLUMNS = 3;
const WEIGHT_DIGITS = 4;
// The Name, What it does and Remove columns, which every table has
const FIXED_COLUMNS = 3;
// Item keys that don't get a settings column. The table shows most of these in another way.
const NOT_SETTING_COLUMNS = new Set([
  "fn",
  "params",
  "weight",
  "time_out",
  "description",
  "units",
  "interval_range_s",
  "duration_range_s",
]);

/** Each observation's size, or null where it's unknown because the item is new or has changed. */
type ItemSizes = Record<string, number | null>;

interface ItemTableProps {
  /** The page's title, like "Rewards" */
  title: string;
  managerId: string;
  managerClass: string;
  /** The schema of one item */
  item: Schema;
  /** The items, by name */
  value: unknown;
  /** The path the server uses for the items' problems, like "managers[4] (rewards).cfg" */
  path: string;
  /** The name of the selected item. Null means the manager's own settings are selected. */
  selected: string | null;
  onSelect: (key: string | null) => void;
  onChange: (items: Record<string, unknown>) => void;
  /** For observations: the items' sizes, from the last build check */
  sizes?: ItemSizes;
  /** For observations: how many steps of them the policy sees at once */
  history?: number;
  /** For observations: run the build check, which finds the sizes */
  onCheck?: () => void;
  checking?: boolean;
  /** For events: how long an episode lasts, in seconds. Null means episodes have no limit. */
  episodeSec?: number | null;
  /** A menu of the other managers, for the title */
  switcher?: ReactNode;
  /**
   * For a manager with items in more than one argument, like an event manager's on_reset and
   * on_interval. Each argument gets a table in its own section of the page.
   */
  section?: {
    title: string;
    /** Whether this is the first section, which shows the page's title */
    first: boolean;
    /** How many items the manager has in all its sections */
    total: number;
  };
}

/** Rows that go together in the table, with their own button to add to them. */
interface RowGroup {
  /** Null when the table has only one group, which needs no heading */
  title: string | null;
  /** What the button adds, like "a termination" */
  adds: string;
  keys: string[];
  /** The keys a new item in this group starts with */
  extra: Record<string, unknown>;
}

const withArticle = (noun: string) => `${/^[aeiou]/.test(noun) ? "an" : "a"} ${noun}`;

/** The size of all the observations together, or null if any item's size is unknown. */
function totalSize(keys: string[], sizes: ItemSizes): number | null {
  let total = 0;
  for (const key of keys) {
    const size = sizes[key];
    if (size == null) return null;
    total += size;
  }
  return total;
}

/** The class for a weight's color. A negative weight is a penalty. */
function weightClass(weight: number | null): string {
  if (weight === null) return "item-weight";
  return weight < 0 ? "item-weight penalty" : "item-weight reward";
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
  // Events that run on a timer have a When column, which puts their two time ranges in words
  const timed = Boolean(item.properties?.interval_range_s);

  // A setting gets a column if any item sets it, like an observation's noise
  const isSetByAnItem = (setting: string) => keys.some((key) => isPlainObject(items[key]) && setting in items[key]);
  const columns = Object.keys(item.properties ?? {})
    .filter((setting) => !NOT_SETTING_COLUMNS.has(setting) && isSetByAnItem(setting))
    .slice(0, MAX_SETTING_COLUMNS);
  const columnCount = FIXED_COLUMNS + columns.length + (weighted ? 1 : 0) + (sizes ? 1 : 0) + (timed ? 1 : 0);

  // A termination's time_out flag says whether it ends the episode as a timeout or a failure.
  // Show the two as separate groups.
  const isTimeout = (key: string) => isPlainObject(items[key]) && items[key].time_out === true;
  const failures = keys.filter((key) => !isTimeout(key));
  const timeouts = keys.filter(isTimeout);
  const groups: RowGroup[] = item.properties?.time_out
    ? [
        { title: "Failures", adds: "a termination", keys: failures, extra: {} },
        { title: "Timeouts", adds: "a timeout", keys: timeouts, extra: { time_out: true } },
      ]
    : [{ title: null, adds: withArticle(noun), keys, extra: {} }];
  const keysInRowOrder = groups.flatMap((group) => group.keys);

  let count = String(keys.length);
  if (section) {
    count = String(section.total);
  } else if (sizes) {
    const total = totalSize(keys, sizes);
    if (total !== null) count = `${total * history} values`;
  }

  const add = (fn: string, extra: Record<string, unknown>) => {
    const [key, added] = newItem(keys, item, fn, extra, registry, targets);
    onChange({ ...items, [key]: added });
    onSelect(key);
  };
  const pickToAdd = (choice: string, extra: Record<string, unknown>) => {
    if (choice !== WRITE_YOUR_OWN) {
      add(choice, extra);
      return;
    }
    const kind = FUNCTION_KINDS[category];
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: (fn) => add(fn, extra) });
  };
  const remove = (key: string) => {
    const { [key]: _, ...rest } = items;
    onChange(rest);
    if (selected === key) onSelect(null);
  };

  // The up and down arrow keys select the row above or below
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const index = selected ? keysInRowOrder.indexOf(selected) : -1;
    const lastIndex = keysInRowOrder.length - 1;
    const nextIndex = event.key === "ArrowDown" ? Math.min(index + 1, lastIndex) : Math.max(index - 1, 0);
    const nextKey = keysInRowOrder[nextIndex];
    if (nextKey) onSelect(nextKey);
  };

  const renderRow = (key: string) => {
    const term = isPlainObject(items[key]) ? items[key] : {};
    const { fn, short, summary } = itemFunction(term);
    const module = fn.includes(".") ? fn.slice(0, fn.lastIndexOf(".")) : "";
    // Whether the function is from one of the user's own modules
    const isYours = Boolean(code?.modules.includes(module));
    const isCode = tagOf(term.fn) === "$code";
    const doc = registry?.functions[fn]?.doc ?? "";
    const about = isCode ? "Python the builder can't edit" : aboutOf(doc);
    const hasProblems = problems.some((problem) => problem.where.startsWith(`${path}.${key}`));
    const weight = typeof term.weight === "number" ? term.weight : null;
    const size = sizes?.[key];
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
            {hasProblems && (
              <span className="dot status-failed" role="img" aria-label="Has problems" title="Has problems" />
            )}
          </span>
          {short && short !== key && <span className="item-fn">{short}</span>}
          {isYours && (
            <span className="badge yours" title={`Your function, in ${module}.py`}>
              yours
            </span>
          )}
          {/* On a narrow screen, styles.css shows this in place of the What it does column */}
          {about && <span className="item-about-folded">{about}</span>}
        </td>
        <td className="item-about">
          {about || <span className="muted">{fn || "No function yet"}</span>}
          {summary && <span className="item-args">{summary}</span>}
        </td>
        {sizes && (
          <td className="item-size">
            {size ?? (
              <span className="faint" title="Check the build to learn it">
                ?
              </span>
            )}
          </td>
        )}
        {timed && (
          <td className="item-when">
            <EventTiming event={term} />
          </td>
        )}
        {columns.map((setting) => (
          <td key={setting} className="item-setting">
            {setting in term ? itemSettingText(term[setting]) : <span className="faint">—</span>}
          </td>
        ))}
        {weighted && (
          <td className={weightClass(weight)}>{weight === null ? "—" : Number(weight.toPrecision(WEIGHT_DIGITS))}</td>
        )}
        <td className="item-remove">
          <button
            className="icon-button"
            title={`Remove ${key}`}
            aria-label={`Remove ${key}`}
            onClick={(event) => {
              // Stops the row from selecting the item that's being removed
              event.stopPropagation();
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
      {groups.map((group) => (
        <FnPicker
          key={group.adds}
          className="add-item"
          category={category}
          placeholder={`+ Add ${group.adds}…`}
          onPick={(choice) => pickToAdd(choice, group.extra)}
        />
      ))}
    </div>
  );

  return (
    <div className="item-page">
      {(!section || section.first) && (
        <header className="item-page-head">
          <PageTitle
            title={title}
            count={count}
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
              {columns.map((setting) => (
                <th key={setting}>{humanize(setting)}</th>
              ))}
              {weighted && <th className="item-weight">Weight</th>}
              <th aria-label="Remove" />
            </tr>
          </thead>
          {groups.map((group) => (
            <tbody key={group.adds}>
              {group.title && (
                <tr className="item-group">
                  <td colSpan={columnCount}>
                    {group.title} <span className="faint">{group.keys.length}</span>
                  </td>
                </tr>
              )}
              {group.keys.map(renderRow)}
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

interface SizeSegment {
  key: string;
  size: number | null;
  /** Which of the policy's values the observation fills, like "values 3–5" */
  span: string;
}

/** Each observation's place in what the policy sees. Places after an unknown size are unknown too. */
function sizeSegments(keys: string[], sizes: ItemSizes): SizeSegment[] {
  const segments: SizeSegment[] = [];
  let start: number | null = 0;
  for (const key of keys) {
    const size: number | null = sizes[key] ?? null;
    if (start === null || size === null) {
      segments.push({ key, size, span: "size unknown" });
      start = null;
      continue;
    }
    const span = size === 1 ? `value ${start}` : `values ${start}–${start + size - 1}`;
    segments.push({ key, size, span });
    start += size;
  }
  return segments;
}

interface SizeBarProps {
  keys: string[];
  sizes: ItemSizes;
  history: number;
  selected: string | null;
  onSelect: (key: string) => void;
  onCheck?: () => void;
  checking?: boolean;
}

/**
 * A bar that shows the order of the observations the policy sees, and how many values each adds.
 * To load a policy trained before, these have to be the same as when it was trained.
 */
function SizeBar({ keys, sizes, history, selected, onSelect, onCheck, checking }: SizeBarProps) {
  const unknown = keys.filter((key) => sizes[key] == null);
  const unknownNote =
    unknown.length === keys.length
      ? "Sizes come from building it. "
      : `${unknown.join(", ")} changed since the last build check. `;
  return (
    <div className="size-bar-wrap">
      <div className="size-bar" role="group" aria-label="Where each observation sits">
        {sizeSegments(keys, sizes).map(({ key, size, span }) => {
          const isSelected = key === selected;
          return (
            <button
              key={key}
              className={`size-seg${isSelected ? " selected" : ""}${size === null ? " unknown" : ""}`}
              aria-pressed={isSelected}
              style={{ flexGrow: size ?? 1 }}
              title={`${key}: ${span}`}
              onClick={() => onSelect(key)}
            >
              <span>{key}</span>
            </button>
          );
        })}
      </div>
      <p className="muted small size-note">
        {history > 1 && <>The policy sees the last {history} steps of these, one after another. </>}
        {unknown.length > 0 && (
          <>
            {unknownNote}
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

/** A time range's low and high ends, in seconds. */
type TimeRange = [low: number, high: number];

/** When an event happens, in words, like "every 4–8 s, for 0.1–0.3 s". */
function EventTiming({ event }: { event: Record<string, unknown> }) {
  const interval = event.interval_range_s;
  const duration = event.duration_range_s;
  // An event without an interval only happens when code triggers it
  if (interval == null) return <span className="faint">on trigger</span>;
  const longestInterval = timeRange(interval)?.[1];
  if (longestInterval === 0 && duration == null) return <>every step</>;
  return (
    <>
      every {itemSettingText(interval)} s{duration != null && <>, for {itemSettingText(duration)} s</>}
    </>
  );
}

/** A setting as a time range, or null if it isn't one. A single number is both ends. */
function timeRange(value: unknown): TimeRange | null {
  if (typeof value === "number") return [value, value];
  const isPair = Array.isArray(value) && value.length === 2 && value.every((end) => typeof end === "number");
  return isPair ? (value as TimeRange) : null;
}

// The example episode's length when episodes have no limit
const OPEN_EPISODE_SEC = 20;
// Only draw this many of each event, in case it happens very often
const MAX_EXAMPLE_EVENTS = 200;
// The shortest time from one event to the next
const MIN_EVENT_GAP_SEC = 0.01;

/** An event that happens at random intervals. */
interface TimedEvent {
  key: string;
  interval: TimeRange;
  /** Null for an event that happens all at once */
  duration: TimeRange | null;
}

/** When one event happens in the example episode. */
interface TimelineLane {
  key: string;
  /** Each time it happens, as its start and end in seconds */
  spans: [start: number, end: number][];
  everyStep: boolean;
}

function timedEvents(items: Record<string, unknown>): TimedEvent[] {
  return Object.entries(items).flatMap(([key, item]) => {
    const isItem = isPlainObject(item);
    if (!isItem) return [];
    const interval = timeRange(item.interval_range_s);
    const duration = timeRange(item.duration_range_s);
    return interval ? [{ key, interval, duration }] : [];
  });
}

/**
 * A small random number generator, for numbers from 0 to 1. The same seed always gives the same
 * numbers. The constants are the usual ones for a linear congruential generator.
 */
function seededRandom(seed: number): () => number {
  const modulus = 2 ** 31;
  // Spreads out seeds that are close together, like 1 and 2
  let state = seed * 2654435761;
  return () => {
    state = (state * 1103515245 + 12345) % modulus;
    return state / modulus;
  };
}

/** Pick when each event happens in one episode, from its ranges, as the event manager does. */
function exampleLanes(events: TimedEvent[], episodeSec: number, seed: number): TimelineLane[] {
  const random = seededRandom(seed);
  const pickFrom = ([low, high]: TimeRange) => low + random() * (high - low);
  return events.map(({ key, interval, duration }) => {
    const longestInterval = interval[1];
    // With no wait and no duration, the event happens every step, so draw it as a solid line
    if (longestInterval <= 0 && !duration) return { key, spans: [[0, episodeSec]], everyStep: true };
    const spans: TimelineLane["spans"] = [];
    let start = pickFrom(interval);
    while (start < episodeSec && spans.length < MAX_EXAMPLE_EVENTS) {
      const lasts = duration ? pickFrom(duration) : 0;
      const end = start + lasts;
      spans.push([start, Math.min(end, episodeSec)]);
      // The wait for the next one starts when this one ends
      start = end + Math.max(pickFrom(interval), MIN_EVENT_GAP_SEC);
    }
    return { key, spans, everyStep: false };
  });
}

interface TimelineProps {
  items: Record<string, unknown>;
  episodeSec: number | null;
  selected: string | null;
  onSelect: (key: string) => void;
}

/**
 * An example episode that shows when each event happens. It helps to see how often events
 * overlap, and how much of an episode they fill.
 */
function Timeline({ items, episodeSec, selected, onSelect }: TimelineProps) {
  const shownSec = episodeSec ?? OPEN_EPISODE_SEC;
  const [seed, setSeed] = useState(1);
  // Compare the events as JSON, because every render makes a new list
  const eventsJson = JSON.stringify(timedEvents(items));
  const lanes = useMemo(() => exampleLanes(JSON.parse(eventsJson), shownSec, seed), [eventsJson, shownSec, seed]);
  if (!lanes.length) return null;
  const percent = (seconds: number) => `${(seconds / shownSec) * 100}%`;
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
          aria-pressed={key === selected}
          onClick={() => onSelect(key)}
        >
          <span className="timeline-name">{key}</span>
          <span className="timeline-track">
            {spans.map(([start, end], index) => {
              const isLasting = end > start;
              return (
                <span
                  key={index}
                  className={`timeline-mark${isLasting ? " lasting" : ""}`}
                  // At least 3px wide, so a short event can still be seen
                  style={{ left: percent(start), width: isLasting ? `max(3px, ${percent(end - start)})` : undefined }}
                  title={isLasting ? `${start.toFixed(1)}–${end.toFixed(1)} s` : `${start.toFixed(1)} s`}
                />
              );
            })}
          </span>
          <span className="timeline-count muted">{everyStep ? "all" : `${spans.length}×`}</span>
        </button>
      ))}
      <div className="timeline-axis">
        <span>0 s</span>
        <span>{shownSec} s</span>
      </div>
    </section>
  );
}

const SETTING_DIGITS = 3;

const numberText = (value: unknown) =>
  typeof value === "number" ? String(Number(value.toPrecision(SETTING_DIGITS))) : JSON.stringify(value);

/** A setting in a few characters, like "0.1" or "0.5 – 1.2". */
function itemSettingText(value: unknown): string {
  if (value === null) return "none";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") return numberText(value);
  if (typeof value === "string") return value;
  const isList = Array.isArray(value);
  if (isList) {
    const parts = value.map(numberText);
    return parts.length === 2 ? parts.join(" – ") : parts.join(", ");
  }
  const tagged = isPlainObject(value) ? value : {};
  const tag = tagOf(tagged);
  if (tag === "$ref") return `→ ${String(tagged.$ref)}`;
  const args = tagged.args;
  const hasArgs = tag === "$obj" && isPlainObject(args);
  // A NoisyValue's arguments are its value and noise, like "0.5 ± 0.1"
  if (hasArgs) return Object.values(args).map(numberText).join(" ± ");
  return "…";
}
