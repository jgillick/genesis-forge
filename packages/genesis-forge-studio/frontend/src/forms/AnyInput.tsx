import { useEffect, useState } from "react";
import { useFieldLabel } from "./formContext";
import type { InputProps } from "./inputProps";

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
