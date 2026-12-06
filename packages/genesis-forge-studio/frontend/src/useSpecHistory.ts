// The spec being built, and undo and redo through its edits
import { useCallback, useRef, useState } from "react";
import type { SpecData } from "./api";

// Edits closer together than this are one step to undo, so typing a number isn't a step a digit
const UNDO_GROUP_MS = 500;
const UNDO_STEPS = 200;

/** A change to the spec, made on a copy of it, which can be undone. */
export type SpecEdit = (change: (draft: SpecData) => void) => void;

export function useSpecHistory() {
  const [spec, setSpec] = useState<SpecData | null>(null);
  // The spec is mirrored in a ref so an edit can record what it replaces without a state
  // updater, which StrictMode runs twice
  const specRef = useRef<SpecData | null>(null);
  const history = useRef({ past: [] as SpecData[], future: [] as SpecData[], lastEdit: 0 });
  const [steps, setSteps] = useState({ undo: 0, redo: 0 });
  const show = useCallback((next: SpecData) => {
    specRef.current = next;
    setSpec(next);
    setSteps({ undo: history.current.past.length, redo: history.current.future.length });
  }, []);

  /** Start again from a spec just read, with nothing to undo. */
  const reset = useCallback(
    (next: SpecData) => {
      history.current = { past: [], future: [], lastEdit: 0 };
      show(next);
    },
    [show],
  );

  /** Change the spec through a copy, so React sees a new one, and so it can be undone. */
  const edit: SpecEdit = useCallback(
    (change) => {
      const current = specRef.current;
      if (!current) return;
      const draft = structuredClone(current);
      change(draft);
      const h = history.current;
      const now = Date.now();
      if (now - h.lastEdit > UNDO_GROUP_MS) {
        h.past.push(current);
        if (h.past.length > UNDO_STEPS) h.past.shift();
      }
      h.lastEdit = now;
      h.future = [];
      show(draft);
    },
    [show],
  );

  const undo = useCallback(() => {
    const h = history.current;
    const previous = h.past.pop();
    if (!previous || !specRef.current) return;
    h.future.push(specRef.current);
    // The next edit starts a step of its own, rather than joining the one undone
    h.lastEdit = 0;
    show(previous);
  }, [show]);

  const redo = useCallback(() => {
    const h = history.current;
    const next = h.future.pop();
    if (!next || !specRef.current) return;
    h.past.push(specRef.current);
    h.lastEdit = 0;
    show(next);
  }, [show]);

  return { spec, specRef, steps, reset, edit, undo, redo };
}
