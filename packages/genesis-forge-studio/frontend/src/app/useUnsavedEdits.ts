import { useCallback, useRef } from "react";

export type UnsavedEdits = ReturnType<typeof useUnsavedEdits>;

/** Whether the spec or the code editor has unsaved edits, which leaving the experiment would lose. */
export function useUnsavedEdits() {
  const hasEdits = useRef(false);
  const setHasEdits = useCallback((dirty: boolean) => {
    hasEdits.current = dirty;
  }, []);
  /** Ask before losing unsaved edits. Returns true when there are none, or the user accepts. */
  const confirmLeave = useCallback(
    () => !hasEdits.current || confirm("You have unsaved changes. Leave and lose them?"),
    [],
  );
  return { hasEdits, setHasEdits, confirmLeave };
}
