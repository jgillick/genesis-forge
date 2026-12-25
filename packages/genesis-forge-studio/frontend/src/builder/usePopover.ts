import { useCallback, useRef, useState } from "react";

/** Whether a popover is open, and the button that opens it. */
export function usePopover() {
  const [isOpen, setIsOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const toggle = useCallback(() => setIsOpen((open) => !open), []);
  const close = useCallback(() => setIsOpen(false), []);
  /** Close it and focus its button, so the keyboard carries on from there */
  const closeToButton = useCallback(() => {
    setIsOpen(false);
    button.current?.focus();
  }, []);
  return { isOpen, button, toggle, close, closeToButton };
}

export type Popover = ReturnType<typeof usePopover>;
