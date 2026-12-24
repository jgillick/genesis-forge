// Fields that name the robot's joints or links. You pick from the robot's own names, or type a pattern.
import { KeyboardEvent, useContext, useEffect, useId, useState } from "react";
import type { Schema } from "../shared/api";
import { FieldLabelContext, FormContext, NameTarget, partLabel, pointing, useFieldLabel } from "./formContext";
import { NoisyNumber, NumberInput, RangeInput, RenameInput } from "./inputs";
import { exactPattern, fullMatch, groupPatterns, isPlainObject, tagOf } from "../shared/spec";

type NameKind = NameTarget["kind"];

/** The pattern that matches every name */
const EVERY_NAME = ".*";

/** What each line of per-joint values holds: a number that can have noise, a plain number, or a low and high. */
type Cell = "noisy" | "number" | "range";

const isString = (value: unknown): value is string => typeof value === "string";
const isNoisyValue = (schema: Schema) => schema["x-obj"] === "NoisyValue";

/** Whether a schema is a pair of numbers, like (low, high). */
function isRange(schema: Schema | undefined): boolean {
  if (schema?.type !== "array" || schema.prefixItems?.length !== 2) return false;
  return schema.prefixItems.every((item) => item.type === "number");
}

/**
 * How to edit a value that can be set for every joint at once: what it holds, and whether it can
 * also be a dict from joint names or patterns to values. Null for any other schema.
 */
export function perNameShape(schema: Schema): { cell: Cell; perName: boolean } | null {
  const variants = (schema.anyOf ?? []).filter((variant) => variant.type !== "null");
  const dict = variants.find((variant) => variant.type === "object" && !variant.properties);
  const single = variants.filter((variant) => variant !== dict);

  const takesNumber = variants.some((variant) => variant.type === "number");
  const takesNoise = variants.some(isNoisyValue);
  if (takesNumber && takesNoise) {
    const takesMore = single.some((variant) => variant.type !== "number" && !isNoisyValue(variant));
    return takesMore ? null : { cell: "noisy", perName: Boolean(dict) };
  }

  // A dict whose values are the same kind as the single value holds one value per joint
  if (!dict || single.length !== 1) return null;
  const dictValue = typeof dict.additionalProperties === "object" ? dict.additionalProperties : undefined;
  if (single[0].type === "number" && dictValue?.type === "number") return { cell: "number", perName: true };
  const bothRanges = isRange(single[0]) && isRange(dictValue);
  return bothRanges ? { cell: "range", perName: true } : null;
}

/** The value a new line starts with. */
const blankCell = (cell: Cell) => (cell === "range" ? [-1, 1] : 0);

/** One line of per-joint values. The pattern is null for a single value that applies to every joint. */
type PerNameLine = [pattern: string | null, value: unknown];

/**
 * One value for every joint, or a value per joint name or pattern. A single value has no name.
 * Adding a second line turns the values into a dict.
 */
export function PerNameValues({
  cell,
  value,
  onChange,
}: {
  cell: Cell;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const { names, pointAt } = useContext(FormContext);
  const label = useFieldLabel();
  const joints = names?.joint ?? [];
  const isPerName = isPlainObject(value) && tagOf(value) === null;
  const lines: PerNameLine[] = isPerName ? Object.entries(value) : [[null, value ?? blankCell(cell)]];

  const write = (newLines: PerNameLine[]) => {
    const isSingleValue = newLines.length === 1 && newLines[0][0] === null;
    if (isSingleValue) {
      onChange(newLines[0][1]);
      return;
    }
    const named = newLines.map(([pattern, lineValue]) => [pattern ?? EVERY_NAME, lineValue]);
    onChange(Object.fromEntries(named));
  };

  const hasLine = (pattern: string) => lines.some(([existing]) => existing === pattern);

  const add = (pattern: string) => {
    const isTaken = hasLine(pattern);
    if (isTaken) return;
    // Start with a copy of the last line's value, since the new one is usually close to it
    const lastValue = lines[lines.length - 1]?.[1];
    const newValue = structuredClone(lastValue) ?? blankCell(cell);
    write([...lines, [pattern, newValue]]);
  };

  const rename = (from: string, to: string) => {
    const isTaken = hasLine(to);
    if (isTaken) return `'${to}' is already here.`;
    write(lines.map(([pattern, lineValue]) => [pattern === from ? to : pattern, lineValue]));
    return null;
  };

  const setLine = (index: number, newValue: unknown) =>
    write(lines.map(([pattern, lineValue], other) => [pattern, other === index ? newValue : lineValue]));

  const removeLine = (index: number) => write(lines.filter((_, other) => other !== index));

  return (
    <div className="per-name">
      {lines.map(([pattern, lineValue], index) => {
        const lineName = pattern ?? "every joint";
        return (
          <div
            key={pattern ?? "*"}
            className="per-name-row"
            {...pointing(pointAt, { kind: "joint", patterns: [pattern ?? EVERY_NAME] })}
          >
            {pattern === null ? (
              <span className="per-name-all">{lineName}</span>
            ) : (
              <span className="per-name-key" title={matchTitle(pattern, joints)}>
                <RenameInput
                  label="Joint name or pattern"
                  value={pattern}
                  onRename={(newPattern) => rename(pattern, newPattern)}
                />
                {joints.length > 0 && <span className="match-count">{matching(pattern, joints).length}</span>}
              </span>
            )}
            <FieldLabelContext.Provider value={partLabel(label, lineName)}>
              <CellInput cell={cell} value={lineValue} onChange={(newValue) => setLine(index, newValue)} />
            </FieldLabelContext.Provider>
            {lines.length > 1 && (
              <button
                className="icon-button"
                title="Remove this line"
                aria-label={`Remove ${lineName}`}
                onClick={() => removeLine(index)}
              >
                ×
              </button>
            )}
          </div>
        );
      })}
      <NamePicker
        kind="joint"
        names={joints}
        taken={lines.map(([pattern]) => pattern ?? EVERY_NAME)}
        onPick={add}
        title="Set it for a joint or group"
      />
    </div>
  );
}

function CellInput({ cell, value, onChange }: { cell: Cell; value: unknown; onChange: (value: unknown) => void }) {
  if (cell === "range") return <RangeInput value={value} onChange={onChange} />;
  if (cell === "number") return <NumberInput value={value} onChange={onChange} />;
  return <NoisyNumber value={value} onChange={onChange} />;
}

/** The names a pattern matches. */
const matching = (pattern: string, names: string[]) => names.filter((name) => fullMatch(pattern, name));

/** A tooltip with the names a pattern matches. Empty until the robot's names have loaded. */
function matchTitle(pattern: string, names: string[]): string {
  if (!names.length) return "";
  const matched = matching(pattern, names);
  return matched.length ? `Matches ${matched.join(", ")}` : "Matches nothing";
}

/** The patterns in a value that can be one pattern or a list of them. */
function patternsOf(value: unknown): string[] {
  if (typeof value === "string") return [value];
  return Array.isArray(value) ? value.filter(isString) : [];
}

/** A list of joint or link names, or patterns for them. */
export function NamesField({
  kind,
  value,
  onChange,
  nullable,
}: {
  kind: NameKind;
  value: unknown;
  onChange: (value: unknown) => void;
  /** Whether to write an empty list as None */
  nullable: boolean;
}) {
  const { names, pointAt } = useContext(FormContext);
  const allNames = names?.[kind] ?? [];
  const patterns = patternsOf(value);
  const covered = allNames.filter((name) => patterns.some((pattern) => fullMatch(pattern, name)));
  const coversAll = covered.length === allNames.length;

  const setPatterns = (newPatterns: string[]) => {
    const isNone = nullable && newPatterns.length === 0;
    onChange(isNone ? null : newPatterns);
  };

  return (
    <div className="names-field" {...pointing(pointAt, { kind, patterns })}>
      <div className="chips">
        {patterns.map((pattern) => (
          <span
            key={pattern}
            className="chip"
            title={matchTitle(pattern, allNames)}
            onMouseEnter={() => pointAt?.("hover", { kind, patterns: [pattern] })}
            // The pointer is still over the field, so show all of the field's names again
            onMouseLeave={() => pointAt?.("hover", { kind, patterns })}
          >
            <span className="mono">{pattern === EVERY_NAME ? `every ${kind}` : pattern}</span>
            {allNames.length > 0 && <span className="match-count">{matching(pattern, allNames).length}</span>}
            <button
              aria-label={`Remove ${pattern}`}
              onClick={() => setPatterns(patterns.filter((other) => other !== pattern))}
            >
              ×
            </button>
          </span>
        ))}
        <NamePicker
          kind={kind}
          names={allNames}
          taken={patterns}
          covered={covered}
          onPick={(pattern) => setPatterns([...patterns, pattern])}
          title={`Add ${kind}s`}
        />
      </div>
      {allNames.length > 0 && (
        <p className="muted small">
          {coversAll ? `All ${allNames.length} ${kind}s` : `${covered.length} of ${allNames.length} ${kind}s`}
          {covered.length > 0 && !coversAll && `: ${covered.join(", ")}`}
        </p>
      )}
    </div>
  );
}

/**
 * The links of a URDF to keep separate, like an IMU's mount, instead of merging them into their
 * parents. These are exact names, not patterns. The list has the links on fixed joints and the
 * ones already kept, sorted by name so that ticking a link doesn't move it.
 */
export function KeptLinksField({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const { names } = useContext(FormContext);
  const kept = Array.isArray(value) ? value.filter(isString) : [];
  const merged = names?.merged ?? [];
  const choices = [...new Set([...kept, ...merged])].sort();
  if (!choices.length) {
    return (
      <p className="muted small">
        {names ? "None of its links are merged into others." : "The robot hasn't loaded yet."}
      </p>
    );
  }

  const setKept = (link: string, keep: boolean) =>
    onChange(keep ? [...kept, link] : kept.filter((other) => other !== link));

  return (
    <div className="kept-links">
      {choices.map((link) => (
        <label key={link} className="toggle">
          <input
            type="checkbox"
            checked={kept.includes(link)}
            onChange={(event) => setKept(link, event.target.checked)}
          />
          <span className="mono">{link}</span>
        </label>
      ))}
    </div>
  );
}

/** A choice in the name picker's list. */
interface NameOption {
  pattern: string;
  label: string;
  /** How many names the pattern matches */
  note?: string;
  /** The pattern is the text you typed, not a suggestion */
  typed?: boolean;
}

/**
 * The names and patterns to suggest: every name, then groups like every hip, then each name.
 * Leaves out patterns the field already has, and names those patterns already cover.
 */
function nameOptions(kind: NameKind, names: string[], taken: string[], covered: string[]): NameOption[] {
  const everyName: NameOption = {
    pattern: EVERY_NAME,
    label: `Every ${kind}`,
    note: names.length ? `${names.length}` : undefined,
  };
  const groups: NameOption[] = groupPatterns(names).map(({ pattern, count }) => ({
    pattern,
    label: pattern,
    note: `${count}`,
  }));
  const singles: NameOption[] = names
    .filter((name) => !covered.includes(name))
    .map((name) => ({ pattern: exactPattern(name), label: name }));
  return [everyName, ...groups, ...singles].filter((option) => !taken.includes(option.pattern));
}

/** The options that contain the typed text, ignoring case. */
function searchOptions(options: NameOption[], query: string): NameOption[] {
  const wanted = query.toLowerCase();
  return options.filter((option) => `${option.label} ${option.pattern}`.toLowerCase().includes(wanted));
}

/**
 * A + button that opens a search over the robot's joints or links, and groups of them. The text
 * you type can also be added as a pattern.
 */
function NamePicker({
  kind,
  names,
  taken,
  covered = [],
  onPick,
  title,
}: {
  kind: NameKind;
  names: string[];
  /** The patterns the field already has */
  taken: string[];
  /** The names the field's patterns already match */
  covered?: string[];
  onPick: (pattern: string) => void;
  title: string;
}) {
  const { pointAt } = useContext(FormContext);
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  // Escape puts the focus back on the + button. Clicking elsewhere leaves it where you clicked.
  const [focusButton, setFocusButton] = useState(false);
  const listId = useId();
  const optionId = (index: number) => `${listId}-${index}`;

  const query = draft.trim();
  const choices = searchOptions(nameOptions(kind, names, taken, covered), query);
  const canAddTyped = query !== "" && !taken.includes(query) && !choices.some((option) => option.pattern === query);
  if (canAddTyped) {
    // Offer the typed text last, so that Enter takes a suggestion first
    const note = names.length ? `${matching(query, names).length}` : undefined;
    choices.push({ pattern: query, label: query, note, typed: true });
  }
  const currentIndex = Math.min(activeIndex, choices.length - 1);
  const current: NameOption | undefined = choices[currentIndex];
  const currentPattern = current?.pattern;

  // Highlight on the robot what Enter would add
  useEffect(() => {
    if (!open) return;
    const target = currentPattern === undefined ? null : { kind, patterns: [currentPattern] };
    pointAt?.("focus", target);
    // pointAt and kind are left out, so this runs only when the picker opens or the choice changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, currentPattern]);

  const close = () => {
    setOpen(false);
    setDraft("");
    setActiveIndex(0);
    pointAt?.("focus", null);
    pointAt?.("hover", null);
  };
  const pick = (pattern: string) => {
    onPick(pattern);
    close();
  };

  const onKeyDown = (event: KeyboardEvent) => {
    switch (event.key) {
      case "ArrowDown":
        setActiveIndex((index) => Math.min(index + 1, choices.length - 1));
        break;
      case "ArrowUp":
        setActiveIndex((index) => Math.max(index - 1, 0));
        break;
      case "Enter":
        if (!current) return;
        pick(current.pattern);
        break;
      case "Escape":
        setFocusButton(true);
        close();
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  if (!open) {
    return (
      <button
        className="icon-button add-name"
        title={title}
        aria-label={title}
        autoFocus={focusButton}
        onClick={() => {
          setFocusButton(false);
          setOpen(true);
        }}
      >
        +
      </button>
    );
  }
  return (
    // Keep focus events from the field around the picker, which would highlight all of its names
    <div
      className="name-picker"
      onFocus={(event) => event.stopPropagation()}
      onBlur={(event) => event.stopPropagation()}
    >
      <input
        className="input mono"
        autoFocus
        role="combobox"
        aria-label={title}
        aria-expanded={choices.length > 0}
        aria-controls={listId}
        aria-activedescendant={current ? optionId(currentIndex) : undefined}
        placeholder={`A ${kind}, a group or a pattern`}
        title="Pick one, or type a regular expression, matched against the whole name"
        value={draft}
        onChange={(event) => {
          setDraft(event.target.value);
          setActiveIndex(0);
        }}
        onKeyDown={onKeyDown}
        // Close without adding the typed text. You may have typed it only to see which names match.
        onBlur={close}
      />
      {choices.length > 0 && (
        <ul className="typeahead" role="listbox" id={listId} aria-label={title}>
          {choices.map((option, index) => (
            <li
              key={option.pattern}
              id={optionId(index)}
              role="option"
              aria-selected={option === current}
              className={option === current ? "active" : undefined}
              // Pick on mouse down, because the input's blur closes the list before a click
              onMouseDown={(event) => {
                event.preventDefault();
                pick(option.pattern);
              }}
              onMouseEnter={() => pointAt?.("hover", { kind, patterns: [option.pattern] })}
              onMouseLeave={() => pointAt?.("hover", null)}
            >
              <span className="mono">{option.typed ? `Add pattern ${option.label}` : option.label}</span>
              {option.note !== undefined && <span className="match-count">{option.note}</span>}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
