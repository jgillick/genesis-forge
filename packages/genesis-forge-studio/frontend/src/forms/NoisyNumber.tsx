import { CrossIcon } from "../shared/CrossIcon";
import { NumberInput } from "./NumberInput";
import { partLabel, useFieldLabel } from "./formContext";
import type { InputProps } from "./inputProps";
import { isPlainObject, tagOf } from "../shared/json";

/** The noise a number starts with when you add noise to it, in the number's own unit */
const DEFAULT_NOISE = 0.1;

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
            <CrossIcon />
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
