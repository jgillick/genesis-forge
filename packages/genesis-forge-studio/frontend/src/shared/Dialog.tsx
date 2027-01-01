// A window over the page, like the JSON view or the code editor
import { useLayoutEffect, useRef } from "react";
import type { MouseEvent, ReactNode, SyntheticEvent } from "react";

interface DialogProps {
  /** The dialog's name for screen readers */
  label: string;
  /** A class from styles.css that sets the panel's size */
  className: string;
  onClose: () => void;
  /** Close the dialog when the user clicks outside it */
  closeOnBackdrop?: boolean;
  /** Something is under way that closing the dialog wouldn't stop, so it stays open until that's done */
  busy?: boolean;
  children: ReactNode;
}

/**
 * Uses the browser's modal dialog, which keeps the keyboard inside it while it's open. Esc closes
 * it. The focus then goes back to the element that opened it.
 */
export function Dialog({ label, className, onClose, closeOnBackdrop = false, busy = false, children }: DialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);

  // The browser can only give the focus back while the dialog is still on the page. A layout
  // effect cleans up before React removes the dialog.
  useLayoutEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  const onCancel = (event: SyntheticEvent) => {
    // Stop the browser from closing the dialog itself. onClose makes the parent remove it.
    event.preventDefault();
    if (!busy) onClose();
  };
  const onNativeClose = () => {
    // Chrome closes the dialog itself when Esc is pressed twice
    if (busy) dialog.current?.showModal();
  };
  const onMouseDown = (event: MouseEvent) => {
    // The panel is inside the dialog element. A click on the element itself is outside the panel.
    const isOutside = event.target === event.currentTarget;
    if (closeOnBackdrop && isOutside && !busy) onClose();
  };

  return (
    // The lint rule wants a keyboard way to do what a click outside does. Esc is that.
    // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions
    <dialog
      ref={dialog}
      className="modal-backdrop"
      aria-label={label}
      onCancel={onCancel}
      onClose={onNativeClose}
      onMouseDown={onMouseDown}
    >
      <div className={`modal ${className}`}>{children}</div>
    </dialog>
  );
}
