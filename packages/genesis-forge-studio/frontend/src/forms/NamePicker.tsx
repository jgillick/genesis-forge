import { useState } from "react";
import { NameSearch } from "./NameSearch";
import type { NameTarget } from "./formContext";

export interface NamePickerProps {
  kind: NameTarget["kind"];
  names: string[];
  /** The patterns the field already has */
  taken: string[];
  /** The names the field's patterns already match */
  covered?: string[];
  onPick: (pattern: string) => void;
  title: string;
}

/**
 * A + button that opens a search over the robot's joints or links, and groups of them. The text
 * you type can also be added as a pattern.
 */
export function NamePicker(props: NamePickerProps) {
  const [open, setOpen] = useState(false);
  // Escape puts the focus back on the + button. Clicking elsewhere leaves it where you clicked.
  const [focusButton, setFocusButton] = useState(false);

  if (open) {
    return (
      <NameSearch
        {...props}
        onClose={() => setOpen(false)}
        onEscape={() => {
          setFocusButton(true);
          setOpen(false);
        }}
      />
    );
  }
  return (
    <button
      className="icon-button add-name"
      title={props.title}
      aria-label={props.title}
      autoFocus={focusButton}
      onClick={() => {
        setFocusButton(false);
        setOpen(true);
      }}
    >
      +
    </button>
  );
}
