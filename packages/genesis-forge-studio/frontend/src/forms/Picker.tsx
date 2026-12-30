// Pick from a long list by typing, or by browsing one tag, like "posture". Typing also searches
// each choice's description, so "tilt" finds the reward "flat_orientation_l2".
import { KeyboardEvent, useEffect, useRef, useState } from "react";
import { PickerSearch } from "./PickerSearch";
import type { Choice } from "./pickerChoices";

export interface PickerProps {
  choices: Choice[];
  /** The name of the current choice, if there is one */
  value?: string;
  /** The button's text while nothing is picked, like "+ Add a reward…" */
  placeholder: string;
  onPick: (name: string) => void;
  className?: string;
  /** The placeholder of the empty search field */
  searchHint?: string;
}

/** A button that opens into a search over the choices, with their tags to browse by. */
export function Picker({
  choices,
  value,
  placeholder,
  onPick,
  className = "",
  searchHint = "Type to find one, by name or by what it does",
}: PickerProps) {
  const [open, setOpen] = useState(false);
  // Escape puts the focus back on the button. Clicking elsewhere leaves it where you clicked.
  const [focusButton, setFocusButton] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  // Close when you press outside the picker
  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: PointerEvent) => {
      const isInside = root.current?.contains(event.target as Node) ?? true;
      if (!isInside) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  const start = () => {
    setFocusButton(false);
    setOpen(true);
  };
  const onButtonKeyDown = (event: KeyboardEvent) => {
    const opensList = event.key === "ArrowDown" || event.key === "Enter" || event.key === " ";
    if (!opensList) return;
    event.preventDefault();
    event.stopPropagation();
    start();
  };

  const current = choices.find((choice) => choice.name === value);
  return (
    <div className={`fn-picker ${className}`} ref={root}>
      {open ? (
        <PickerSearch
          choices={choices}
          value={value}
          searchHint={searchHint}
          onPick={(name) => {
            setOpen(false);
            onPick(name);
          }}
          onClose={() => setOpen(false)}
          onEscape={() => {
            setFocusButton(true);
            setOpen(false);
          }}
        />
      ) : (
        <button
          type="button"
          className={`input fn-picker-button${current ? " mono" : ""}`}
          autoFocus={focusButton}
          onClick={start}
          onKeyDown={onButtonKeyDown}
          title={current?.about}
        >
          {current ? current.short : value || placeholder}
        </button>
      )}
    </div>
  );
}
