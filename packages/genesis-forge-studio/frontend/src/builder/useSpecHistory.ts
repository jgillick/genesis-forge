// The spec being built, and undo and redo through its edits
import { useCallback, useRef, useState } from "react";
import type { SpecData } from "../shared/api";

// Edits closer together than this undo as one step, so a number you type isn't a step per digit
const UNDO_GROUP_MS = 500;
// How many steps back undo can go
const MAX_UNDO_STEPS = 200;

/** Changes the spec by changing a copy of it. The change can be undone. */
export type SpecEdit = (change: (draft: SpecData) => void) => void;

interface History {
  /** The specs undo goes back to, the oldest first */
  past: SpecData[];
  /** The specs redo goes forward to, the next one last */
  future: SpecData[];
  /** When the last edit was made, in ms. 0 makes the next edit start a step of its own. */
  lastEditAt: number;
}

const emptyHistory = (): History => ({ past: [], future: [], lastEditAt: 0 });

export type SpecHistory = ReturnType<typeof useSpecHistory>;

export function useSpecHistory() {
  const [spec, setSpec] = useState<SpecData | null>(null);
  // The same spec in a ref, so an edit can record the spec it replaces. A state updater can't do
  // that, because StrictMode runs it twice.
  const specRef = useRef<SpecData | null>(null);
  const historyRef = useRef(emptyHistory());
  // How many steps there are to undo and redo
  const [steps, setSteps] = useState({ undo: 0, redo: 0 });

  const show = useCallback((next: SpecData) => {
    specRef.current = next;
    setSpec(next);
    setSteps({ undo: historyRef.current.past.length, redo: historyRef.current.future.length });
  }, []);

  /** Show a spec just read from its file, with nothing to undo. */
  const reset = useCallback(
    (next: SpecData) => {
      historyRef.current = emptyHistory();
      show(next);
    },
    [show],
  );

  const edit: SpecEdit = useCallback(
    (change) => {
      const current = specRef.current;
      if (!current) return;
      // Change a copy, so React sees a new spec and undo still has the old one
      const draft = structuredClone(current);
      change(draft);

      const history = historyRef.current;
      const now = Date.now();
      const startsNewStep = now - history.lastEditAt > UNDO_GROUP_MS;
      if (startsNewStep) {
        history.past.push(current);
        if (history.past.length > MAX_UNDO_STEPS) history.past.shift();
      }
      history.lastEditAt = now;
      history.future = [];
      show(draft);
    },
    [show],
  );

  const undo = useCallback(() => {
    const history = historyRef.current;
    const previous = history.past.pop();
    if (!previous || !specRef.current) return;
    history.future.push(specRef.current);
    history.lastEditAt = 0;
    show(previous);
  }, [show]);

  const redo = useCallback(() => {
    const history = historyRef.current;
    const next = history.future.pop();
    if (!next || !specRef.current) return;
    history.past.push(specRef.current);
    history.lastEditAt = 0;
    show(next);
  }, [show]);

  return { spec, specRef, steps, reset, edit, undo, redo };
}
