// A window over the page, like the JSON view or the code editor
import { useLayoutEffect, useRef } from "react";
import type { MouseEvent, ReactNode, SyntheticEvent } from "react";

interface DialogProps {
  /** What it's called by a screen reader */
  label: string;
  /** Sets the size of its panel, from styles.css */
  className: string;
  onClose: () => void;
  /** Close it when the page behind it is clicked */
  closeOnBackdrop?: boolean;
  children: ReactNode;
}

/**
 * The browser's own modal dialog. While it's open, the keyboard stays inside it. Esc closes it,
 * and the focus then goes back to what opened it.
 */
export function Dialog({ label, className, onClose, closeOnBackdrop = false, children }: DialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);

  // A layout effect, because the browser can only give the focus back while the dialog is still
  // on the page
  useLayoutEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);

  const onCancel = (event: SyntheticEvent) => {
    // The parent stops showing the dialog, which closes it
    event.preventDefault();
    onClose();
  };
  const onMouseDown = (event: MouseEvent) => {
    // The panel covers the rest of the dialog, so a click on the dialog itself is outside it
    const isOutside = event.target === event.currentTarget;
    if (closeOnBackdrop && isOutside) onClose();
  };

  return (
    // Esc does what a click outside does, so the keyboard isn't missing anything
    // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions
    <dialog ref={dialog} className="modal-backdrop" aria-label={label} onCancel={onCancel} onMouseDown={onMouseDown}>
      <div className={`modal ${className}`}>{children}</div>
    </dialog>
  );
}
