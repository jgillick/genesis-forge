import { NumberInput } from "./NumberInput";
import { partLabel, useFieldLabel } from "./formContext";
import type { InputProps } from "./inputProps";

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
