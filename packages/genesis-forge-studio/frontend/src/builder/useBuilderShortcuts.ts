// The builder's keyboard shortcuts
import { useEffect, useRef } from "react";
import type { RefObject } from "react";

// The fields that undo their own typing, which are all of them but sliders and checkboxes
const TEXT_FIELDS = "input:not([type=range]):not([type=checkbox]), textarea";

/** Whether an event came from inside an element that the CSS selector matches. */
const cameFromInside = (event: Event, cssSelector: string) =>
  event.target instanceof Element && event.target.closest(cssSelector) !== null;

/**
 * Calls onEscape when you press Esc, unless Esc is for something in a field or a dialog. `root` is the builder's
 * outermost element.
 */
export function useEscapeKey(root: RefObject<HTMLDivElement>, onEscape: () => void) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      const inFieldOrDialog = cameFromInside(event, "input, select, textarea, .modal");
      if (inFieldOrDialog) return;
      // The builder stays on the page, hidden, while the runs are shown
      const isHidden = Boolean(root.current?.closest("[hidden]"));
      if (isHidden) return;
      onEscape();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [root, onEscape]);
}

interface SaveAndUndoKeys {
  /** The builder's outermost element, which is hidden while the runs are shown */
  root: RefObject<HTMLDivElement>;
  save: () => void;
  undo: () => void;
  redo: () => void;
}

/** ⌘S saves, ⌘Z undoes, and ⌘⇧Z or ⌘Y redoes. Ctrl works in place of ⌘. */
export function useSaveAndUndoKeys({ root, save, undo, redo }: SaveAndUndoKeys) {
  // The key handler calls the latest save through this ref
  const saveRef = useRef(save);
  saveRef.current = save;
  useEffect(() => {
    const saveWithKeys = () => {
      // Some fields only change the spec when you leave them. Leave the focused field and come back
      // to it, so the save includes what the field shows.
      const field = document.activeElement;
      if (field instanceof HTMLElement) {
        field.blur();
        field.focus();
      }
      saveRef.current();
    };
    const onKey = (event: KeyboardEvent) => {
      const hasModifier = event.metaKey || event.ctrlKey;
      if (!hasModifier || event.defaultPrevented) return;
      // A dialog, like the code editor, has keys of its own
      const inDialog = cameFromInside(event, ".modal");
      if (inDialog) return;

      const key = event.key.toLowerCase();
      if (key === "s") {
        event.preventDefault();
        saveWithKeys();
        return;
      }
      if (key !== "z" && key !== "y") return;
      // The builder stays on the page, hidden, while the runs are shown. Don't undo then.
      const isShown = Boolean(root.current?.offsetParent);
      if (!isShown) return;
      // Leave ⌘Z in a text field to the browser, which undoes the typing
      const inTextField = cameFromInside(event, TEXT_FIELDS);
      if (inTextField) return;
      event.preventDefault();
      if (key === "y" || event.shiftKey) redo();
      else undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [root, undo, redo]);
}
