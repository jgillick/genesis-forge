import { useFieldLabel } from "./formContext";

/** One of a fixed list of values. */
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
  // An option can be any JSON value, and a menu's values are text
  return (
    <select
      className="input"
      aria-label={label}
      value={JSON.stringify(value)}
      onChange={(event) => onChange(JSON.parse(event.target.value))}
    >
      {options.map((option) => (
        <option key={JSON.stringify(option)} value={JSON.stringify(option)}>
          {String(option)}
        </option>
      ))}
    </select>
  );
}
