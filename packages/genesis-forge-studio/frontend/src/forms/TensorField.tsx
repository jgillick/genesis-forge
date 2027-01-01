import { AnyInput } from "./AnyInput";
import { isPlainObject } from "../shared/json";

/** A tensor's values, and whether to repeat them for every environment. */
export function TensorField({ value, onChange }: { value: unknown; onChange: (value: unknown) => void }) {
  const tensor = isPlainObject(value) ? value : { $tensor: [0] };
  return (
    <div className="tensor-field">
      <AnyInput value={tensor.$tensor} onChange={(newValues) => onChange({ ...tensor, $tensor: newValues })} />
      <label className="toggle" title="One copy for every environment, shaped (num_envs, …)">
        <input
          type="checkbox"
          checked={Boolean(tensor.per_env)}
          onChange={(event) => onChange({ ...tensor, per_env: event.target.checked })}
        />
        per env
      </label>
    </div>
  );
}
