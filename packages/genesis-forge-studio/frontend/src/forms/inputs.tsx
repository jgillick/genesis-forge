// The small inputs the forms are made of: numbers, ranges, names and any JSON value.
// Each takes its accessible name from the row it's in, or from its own `label`.
import { ReactNode, useEffect, useState } from "react";
import { FieldLabelContext, partLabel, useFieldLabel } from "./formContext";
import { humanize, isPlainObject, tagOf } from "../shared/spec";

/** Turns off autofill on a form field. Password managers like 1Password otherwise offer to save what you type. */
export const NO_AUTOFILL = { autoComplete: "off", "data-1p-ignore": "", "data-lpignore": "true" } as const;

/** The noise a number starts with when you add noise to it, in the number's own unit */
const DEFAULT_NOISE = 0.1;
/** How many digits of a rate to show, like 33.33 Hz */
const RATE_DIGITS = 4;

interface InputProps {
  value: unknown;
  onChange: (value: unknown) => void;
  /** The accessible name, for an input outside a labelled row */
  label?: string;
}

/** A low and a high number, like the ones clip and limit take. */
export function RangeInput({ value, onChange, label }: InputProps) {
  const fieldLabel = useFieldLabel(label);
  const [low, high] = Array.isArray(value) ? value : [null, null];
  return (
    <div className="range-input">
      <NumberInput
        label={partLabel(fieldLabel, "low")}
        value={low}
        onChange={(newLow) => onChange([newLow, high ?? newLow])}
      />
      <span className="muted">to</span>
      <NumberInput
        label={partLabel(fieldLabel, "high")}
        value={high}
        onChange={(newHigh) => onChange([low ?? newHigh, newHigh])}
      />
    </div>
  );
}

const noisyValue = (value: number, noise: number) => ({ $obj: "NoisyValue", args: { value, noise } });

/** A number that can have noise: a random amount added on each reset. */
export function NoisyNumber({ value, onChange, label }: InputProps) {
  const fieldLabel = useFieldLabel(label);
  const isNoisy = tagOf(value) === "$obj" && isPlainObject(value);
  const args = isNoisy && isPlainObject(value.args) ? value.args : {};
  const base = isNoisy ? args.value : value;
  const baseNumber = typeof base === "number" ? base : 0;
  const noise = args.noise ?? 0;

  const setBase = (newBase: number) => onChange(isNoisy ? noisyValue(newBase, Number(noise)) : newBase);

  return (
    <div className="noisy-number">
      <NumberInput label={fieldLabel} value={base} onChange={setBase} />
      {isNoisy ? (
        <span className="noise" title="Random noise added on each reset, up to this much either way">
          <span className="muted">±</span>
          <NumberInput
            label={partLabel(fieldLabel, "noise")}
            value={noise}
            onChange={(newNoise) => onChange(noisyValue(baseNumber, newNoise))}
          />
          <button
            className="icon-button"
            title="No noise"
            aria-label="Remove the noise"
            onClick={() => onChange(baseNumber)}
          >
            ×
          </button>
        </span>
      ) : (
        <button
          className="add-noise"
          title="Add random noise to it on each reset"
          onClick={() => onChange(noisyValue(baseNumber, DEFAULT_NOISE))}
        >
          ± noise
        </button>
      )}
    </div>
  );
}

/**
 * A name, which changes when you leave the field or press Enter. Renaming on every keystroke
 * would move the item around and rename the references to it each time. The field goes back to
 * the old name when the new one is refused.
 */
export function RenameInput({
  value,
  onRename,
  label,
}: {
  value: string;
  /** Renames the item. Returns null, or the reason the new name is refused. */
  onRename: (to: string) => string | null;
  /** The accessible name, for an input outside a labelled row */
  label?: string;
}) {
  const fieldLabel = useFieldLabel(label);
  const [draft, setDraft] = useState(value);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => setDraft(value), [value]);

  const commit = () => {
    const newName = draft.trim();
    if (!newName || newName === value) {
      setDraft(value);
      return;
    }
    const refusal = onRename(newName);
    setProblem(refusal);
    if (refusal) setDraft(value);
  };

  return (
    <>
      <input
        className="input mono key"
        aria-label={fieldLabel}
        value={draft}
        onChange={(event) => {
          setDraft(event.target.value);
          setProblem(null);
        }}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
      />
      {problem && <p className="bad small">{problem}</p>}
    </>
  );
}

/** A number. The field keeps the text you type, so an unfinished "-" or "0." isn't thrown away. */
export function NumberInput({
  value,
  onChange,
  integer = false,
  step,
  onClear,
  empty,
  hertz = false,
  label,
}: {
  value: unknown;
  onChange: (value: number) => void;
  integer?: boolean;
  step?: number;
  /** What to do when the field is cleared. Without it, clearing the field changes nothing. */
  onClear?: () => void;
  /** What an empty field means, like "None" */
  empty?: string;
  /** The number is in seconds, so show it as a rate too */
  hertz?: boolean;
  /** The accessible name, for an input outside a labelled row */
  label?: string;
}) {
  const fieldLabel = useFieldLabel(label);
  const valueText = typeof value === "number" ? String(value) : "";
  const [draft, setDraft] = useState(valueText);
  useEffect(() => {
    // Replace the text only when it says something else than the value. "0." already says 0.
    const isEmpty = draft.trim() === "";
    const saysValue = isEmpty ? value === null : Number(draft) === value;
    if (!saysValue) setDraft(valueText);
    // Run only when the value changes, not on each keystroke
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);

  const change = (text: string) => {
    setDraft(text);
    const isEmpty = text.trim() === "";
    if (isEmpty) {
      onClear?.();
      return;
    }
    const typedNumber = Number(text);
    const isNumber = Number.isFinite(typedNumber);
    if (isNumber) onChange(integer ? Math.trunc(typedNumber) : typedNumber);
  };

  const defaultStep = integer ? 1 : "any";
  const input = (
    <input
      className="input number"
      type="number"
      aria-label={fieldLabel}
      step={step ?? defaultStep}
      value={draft}
      placeholder={empty}
      onChange={(event) => change(event.target.value)}
      onBlur={() => setDraft(valueText)}
    />
  );
  if (!hertz) return input;

  const rate = typeof value === "number" && value > 0 ? 1 / value : null;
  return (
    <div className="number-with-unit">
      {input}
      {rate !== null && <span className="unit-hint">{Number(rate.toPrecision(RATE_DIGITS))} Hz</span>}
    </div>
  );
}

/** A JSON value as text to edit. Strings are shown without quotes. */
function jsonText(value: unknown): string {
  if (typeof value === "string") return value;
  if (value === undefined) return "";
  return JSON.stringify(value);
}

/**
 * Any JSON value. Text that is valid JSON is read as JSON, so 0.8 is a number and [1, 2] is a
 * list. Any other text is a string.
 */
export function AnyInput({ value, onChange, label }: InputProps) {
  const fieldLabel = useFieldLabel(label);
  const valueText = jsonText(value);
  const [draft, setDraft] = useState(valueText);
  useEffect(() => setDraft(valueText), [valueText]);

  const commit = () => {
    if (draft === valueText) return;
    try {
      onChange(JSON.parse(draft));
    } catch {
      onChange(draft);
    }
  };

  return (
    <input
      className="input mono"
      aria-label={fieldLabel}
      value={draft}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => {
        if (event.key === "Enter") commit();
      }}
    />
  );
}

/**
 * A docstring as one paragraph. Its line breaks are dropped, since they only wrap the source.
 * Text in `backticks` is shown as code.
 */
export function DocText({ text }: { text: string }) {
  const oneLine = text.replace(/\s*\n\s*/g, " ");
  // Splitting on a captured group puts the text between backticks at the odd indexes
  const parts = oneLine.split(/`+([^`]+)`+/);
  return (
    <p className="doc">
      {parts.map((part, index) => {
        const isCode = index % 2 === 1;
        return isCode ? <code key={index}>{part}</code> : part;
      })}
    </p>
  );
}

/** A labelled row, for a setting the builder lays out itself. The inputs above use its label as their name. */
export function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  const labelText = humanize(label);
  return (
    <div className="param">
      <div className="param-name" title={hint ?? label}>
        <span>{labelText}</span>
      </div>
      <div className="param-value">
        <FieldLabelContext.Provider value={labelText}>{children}</FieldLabelContext.Provider>
      </div>
    </div>
  );
}
