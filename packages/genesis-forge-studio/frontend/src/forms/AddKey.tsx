import { useState } from "react";
import { capitalize } from "../shared/words";

/** A field for the name of a new item, and a button that adds it. */
export function AddKey({
  hint,
  taken,
  onAdd,
}: {
  /** What to type, like "new name" */
  hint: string;
  /** The names that are already used, which can't be added again */
  taken: string[];
  onAdd: (key: string) => void;
}) {
  const [draft, setDraft] = useState("");
  const newKey = draft.trim();
  const add = () => {
    const isTaken = taken.includes(newKey);
    if (!newKey || isTaken) return;
    onAdd(newKey);
    setDraft("");
  };
  return (
    <div className="map-add">
      <input
        className="input mono"
        aria-label={capitalize(hint)}
        placeholder={hint}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") add();
        }}
      />
      <button className="add-button" onClick={add} disabled={!newKey}>
        + Add
      </button>
    </div>
  );
}
