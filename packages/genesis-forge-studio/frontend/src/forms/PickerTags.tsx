import { useMemo } from "react";
import { tagsByUse } from "./pickerChoices";
import type { Choice } from "./pickerChoices";

/** Buttons that show only the choices with one tag. */
export function PickerTags({
  choices,
  tag,
  onToggle,
}: {
  choices: Choice[];
  /** The tag that is shown now, or null for all the choices */
  tag: string | null;
  onToggle: (tag: string) => void;
}) {
  const tags = useMemo(() => tagsByUse(choices), [choices]);
  if (tags.length < 2) return null;
  return (
    // Keep the focus in the search field when a tag is pressed, so you can keep typing
    <div
      className="fn-picker-tags"
      role="group"
      aria-label="Show only one tag"
      onPointerDown={(event) => event.preventDefault()}
    >
      {tags.map((name) => (
        <button
          key={name}
          type="button"
          className={name === tag ? "on" : ""}
          aria-pressed={name === tag}
          onClick={() => onToggle(name)}
        >
          {name}
        </button>
      ))}
    </div>
  );
}
