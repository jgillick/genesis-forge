import { useEffect, useRef, useState } from "react";
import type { RefObject } from "react";

/**
 * Whether a menu that hangs from a button is open. A click outside it closes it. So does Esc,
 * which also puts the focus back on the button. Pass the button's ref if something else needs it too.
 */
export function useMenu(ownButton?: RefObject<HTMLButtonElement>) {
  const [open, setOpen] = useState(false);
  // The element that holds the button and the menu
  const container = useRef<HTMLDivElement>(null);
  const newButton = useRef<HTMLButtonElement>(null);
  const button = ownButton ?? newButton;

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (event: MouseEvent) => {
      const isInside = container.current?.contains(event.target as Node);
      if (!isInside) setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      // Stops the builder from closing the open row as well
      event.preventDefault();
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open, button]);

  return { open, setOpen, container, button };
}
