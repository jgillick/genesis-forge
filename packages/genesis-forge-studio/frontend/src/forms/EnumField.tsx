import { useFieldLabel } from "./formContext";

/** One of a fixed list of values. A value that is no longer in the list stays, marked as missing. */
export function EnumField({
  options,
  value,
  onChange,
}: {
  options: unknown[];
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const label = useFieldLabel();
  const isMissing = !options.includes(value);
  // An option can be any JSON value, and a menu's values are text
  return (
    <select
      className="input"
      aria-label={label}
      value={JSON.stringify(value)}
      onChange={(event) => onChange(JSON.parse(event.target.value))}
    >
      {isMissing && <option value={JSON.stringify(value)}>{value ? `${String(value)} (missing)` : "Pick one…"}</option>}
      {options.map((option) => (
        <option key={JSON.stringify(option)} value={JSON.stringify(option)}>
          {String(option)}
        </option>
      ))}
    </select>
  );
}
