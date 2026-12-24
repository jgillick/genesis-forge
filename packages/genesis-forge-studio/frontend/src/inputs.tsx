// The small inputs the forms are made of: numbers, ranges, names and any JSON value
import { ReactNode, useEffect, useState } from "react";
import { humanize, isPlainObject, tagOf } from "./spec";

/** Turns off autofill on a form field. Password managers like 1Password otherwise offer to save what you type. */
export const NO_AUTOFILL = { autoComplete: "off", "data-1p-ignore": "", "data-lpignore": "true" } as const;

/** Low and high, as clip and limit take them. */
export function RangeInput({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const [low, high] = Array.isArray(value) ? value : [null, null];
  return (
    <div className="range-input">
      <NumberInput value={low} onChange={(v) => onChange([v, high ?? v])} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={(v) => onChange([low ?? v, v])} />
    </div>
  );
}

const noisyValue = (value: number, noise: number) => ({ $obj: "NoisyValue", args: { value, noise } });

/** A number, with random noise added to it on each reset if you add some. */
export function NoisyNumber({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const noisy = tagOf(value) === "$obj" && isPlainObject(value);
  const args = noisy && isPlainObject(value.args) ? value.args : {};
  const base = noisy ? args.value : value;
  const baseNumber = typeof base === "number" ? base : 0;
  return (
    <div className="noisy-number">
      <NumberInput value={base} onChange={(v) => onChange(noisy ? noisyValue(v, Number(args.noise ?? 0)) : v)} />
      {noisy ? (
        <span className="noise" title="Random noise added on each reset, up to this much either way">
          <span className="muted">±</span>
          <NumberInput value={args.noise ?? 0} onChange={(n) => onChange(noisyValue(baseNumber, n))} />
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
          onClick={() => onChange(noisyValue(baseNumber, 0.1))}
        >
          ± noise
        </button>
      )}
    </div>
  );
}

/**
 * A name that's renamed when the field is left, so typing doesn't move it around and
 * references to it are renamed once. onRename says whether it was: when it wasn't, as when
 * the name is taken, the field goes back to the name it has.
 */
export function RenameInput({
  value,
  onRename,
}: {
  value: string;
  /** Renames it, or says why it can't be called that */
  onRename: (to: string) => string | null;
}) {
  const [draft, setDraft] = useState(value);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => setDraft(value), [value]);

  const commit = () => {
    const newName = draft.trim();
    if (!newName || newName === value) {
      setDraft(value);
      return;
    }
    const refused = onRename(newName);
    setProblem(refused);
    if (refused) setDraft(value);
  };

  return (
    <>
      <input
        className="input mono key"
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

/** A number, kept as text while it's typed so "-" and "0." aren't thrown away. */
export function NumberInput({
  value,
  onChange,
  integer = false,
  step,
  onClear,
  empty,
  hertz = false,
}: {
  value: unknown;
  onChange: (v: number) => void;
  integer?: boolean;
  step?: number;
  /** Where the field may be cleared, what clearing it does, and what an empty one means */
  onClear?: () => void;
  empty?: string;
  /** Show the seconds as a rate after the field */
  hertz?: boolean;
}) {
  const shown = typeof value === "number" ? String(value) : "";
  const [draft, setDraft] = useState(shown);
  useEffect(() => {
    if (draft.trim() === "" ? value !== null : Number(draft) !== value) setDraft(shown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value]);
  const input = (
    <input
      className="input number"
      type="number"
      step={step ?? (integer ? 1 : "any")}
      value={draft}
      placeholder={empty}
      onChange={(e) => {
        setDraft(e.target.value);
        const n = Number(e.target.value);
        if (e.target.value.trim() === "") {
          onClear?.();
        } else if (Number.isFinite(n)) onChange(integer ? Math.trunc(n) : n);
      }}
      onBlur={() => setDraft(shown)}
    />
  );
  if (!hertz) return input;
  const rate = typeof value === "number" && value > 0 ? 1 / value : null;
  return (
    <div className="number-with-unit">
      {input}
      {rate !== null && <span className="unit-hint">{Number(rate.toPrecision(4))} Hz</span>}
    </div>
  );
}

/**
 * Any JSON value. What's typed is read as JSON when it is JSON, so 0.8 is a number and
 * [1, 2] a list, and as text otherwise.
 */
export function AnyInput({ value, onChange }: { value: unknown; onChange: (v: unknown) => void }) {
  const shown = typeof value === "string" ? value : value === undefined ? "" : JSON.stringify(value);
  const [draft, setDraft] = useState(shown);
  useEffect(() => setDraft(shown), [shown]);
  const commit = () => {
    if (draft === shown) return;
    try {
      onChange(JSON.parse(draft));
    } catch {
      onChange(draft);
    }
  };
  return (
    <input
      className="input mono"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && commit()}
    />
  );
}

/**
 * A docstring, as a paragraph: its line breaks are only where the source wrapped, and
 * `backticks` mark code.
 */
export function DocText({ text }: { text: string }) {
  const parts = text.replace(/\s*\n\s*/g, " ").split(/`+([^`]+)`+/);
  return <p className="doc">{parts.map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))}</p>;
}

/** A labelled row, for the forms the builder lays out itself. */
export function Row({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <div className="param">
      <div className="param-name" title={hint ?? label}>
        <span>{humanize(label)}</span>
      </div>
      <div className="param-value">{children}</div>
    </div>
  );
}
