import { useEffect, useState } from "react";
import { useFieldLabel } from "./formContext";

/**
 * A name, which changes when you leave the field or press Enter. Renaming on every keystroke
 * would move the item around and rename the references to it each time. The field goes back to
 * the old name when the new one is refused.
 */
export function RenameInput({
  value,
  onRename,
  label,
}: {
  value: string;
  /** Renames the item. Returns null, or the reason the new name is refused. */
  onRename: (to: string) => string | null;
  /** The accessible name, for an input outside a labelled row */
  label?: string;
}) {
  const fieldLabel = useFieldLabel(label);
  const [draft, setDraft] = useState(value);
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => setDraft(value), [value]);

  const commit = () => {
    const newName = draft.trim();
    if (!newName || newName === value) {
      setDraft(value);
      return;
    }
    setProblem(onRename(newName));
    // Show the name as it is. If it was renamed, the new one comes in as the value.
    setDraft(value);
  };

  return (
    <>
      <input
        className="input mono key"
        aria-label={fieldLabel}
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
