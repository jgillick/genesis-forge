import { useEffect, useState } from "react";
import { useFieldLabel } from "./formContext";

/** How many digits of a rate to show, like 33.33 Hz */
const RATE_DIGITS = 4;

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
