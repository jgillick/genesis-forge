import { NumberInput } from "../forms/NumberInput";

/** The low and high ends a command is picked between. */
export type Range = [low: number, high: number];

interface RangeInputsProps {
  label: string;
  unit: string;
  range: Range | null;
  onChange: (range: Range) => void;
}

/**
 * The low and high ends of a range. A low end above the high end gets a warning, and neither end
 * is moved to fix it. While you type 0.25, the field holds 0 first, and that would move the
 * other end.
 */
export function RangeInputs({ label, unit, range, onChange }: RangeInputsProps) {
  const [low, high] = range ?? [null, null];
  // While one end isn't set, it mirrors the end you type, because most ranges are symmetric
  const setLow = (newLow: number) => onChange([newLow, high ?? Math.abs(newLow)]);
  const setHigh = (newHigh: number) => onChange([low ?? -Math.abs(newHigh), newHigh]);
  const isBackward = low !== null && high !== null && low > high;

  return (
    <div className="range-inputs">
      <span className="range-label">
        {label} {unit && <span className="muted">{unit}</span>}
      </span>
      <NumberInput value={low} onChange={setLow} label={`${label}, low end`} />
      <span className="muted">to</span>
      <NumberInput value={high} onChange={setHigh} label={`${label}, high end`} />
      {isBackward && <span className="range-backward">The low end is above the high end</span>}
    </div>
  );
}
