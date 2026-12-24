// Pick from a long list by typing, or by browsing one tag, like "posture". Typing also searches
// each choice's description, so "tilt" finds the reward "flat_orientation_l2".
import { CSSProperties, KeyboardEvent, useEffect, useRef, useState } from "react";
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
  /**
   * Position the list against the window instead of the picker. Use it inside something that
   * scrolls, like the outline, which would cut the list off. The list opens upward when there's
   * no room below.
   */
  floating?: boolean;
}

/** The room a floating list needs below the picker to open downward */
const FLOATING_ROOM_PX = 380;

/** The space between the picker and a floating list */
const FLOATING_GAP_PX = 4;

/** Where to put a floating list: below the picker if there's room, or above it. */
function floatingPlace(picker: DOMRect): CSSProperties {
  const roomBelow = window.innerHeight - picker.bottom;
  const vertical =
    roomBelow >= FLOATING_ROOM_PX
      ? { top: picker.bottom + FLOATING_GAP_PX }
      : { top: "auto", bottom: window.innerHeight - picker.top + FLOATING_GAP_PX };
  return { position: "fixed", left: picker.left, ...vertical };
}

/** A button that opens into a search over the choices, with their tags to browse by. */
export function Picker({
  choices,
  value,
  placeholder,
  onPick,
  className = "",
  searchHint = "Type to find one, by name or by what it does",
  floating = false,
}: PickerProps) {
  const [open, setOpen] = useState(false);
  const [place, setPlace] = useState<CSSProperties | undefined>(undefined);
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
    const pickerBox = root.current?.getBoundingClientRect();
    if (floating && pickerBox) setPlace(floatingPlace(pickerBox));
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
          place={place}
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
