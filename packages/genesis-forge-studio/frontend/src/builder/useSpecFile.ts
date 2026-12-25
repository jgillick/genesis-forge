// The spec's file: loading it, saving to it, and noticing when something else changes it
import { MutableRefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorMessage } from "../shared/api";
import type { SavedSpec, SpecData, SpecProblem } from "../shared/api";
import type { SpecEdit } from "./useSpecHistory";

// How often the open spec is compared with its file, which an AI assistant may have changed
const DISK_CHECK_MS = 2000;

// The server's status for a spec whose file is gone, or can't be read as a spec
const HTTP_NOT_FOUND = 404;
// The server's status for a save over a file that something else has changed
const HTTP_CONFLICT = 409;

interface SpecFileOptions {
  experimentId: string;
  spec: SpecData | null;
  /** The newest spec. After an edit it's set before React renders `spec`. */
  specRef: MutableRefObject<SpecData | null>;
  /** Show a spec just read from its file, with nothing to undo */
  reset: (spec: SpecData) => void;
  edit: SpecEdit;
  /** Called after a save, with the problems the server found in the spec */
  onSaved: (problems: SpecProblem[]) => void;
  /** Called after the file's version replaces the spec that was shown */
  onReplaced: () => void;
}

export type SpecFile = ReturnType<typeof useSpecFile>;

export function useSpecFile({ experimentId, spec, specRef, reset, edit, onSaved, onReplaced }: SpecFileOptions) {
  // The file's spec, as JSON text
  const [savedText, setSavedText] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  // The file's version, when something else changed the file while you had unsaved edits
  const [conflict, setConflict] = useState<SavedSpec | null>(null);
  // True when the file was moved or deleted, or can't be read as a spec anymore
  const [missing, setMissing] = useState(false);

  const shownText = useMemo(() => (spec ? JSON.stringify(spec) : ""), [spec]);
  const dirty = spec !== null && shownText !== savedText;

  // The version of the file that the edits were made to
  const revision = useRef("");
  // Counts the saves, so a disk check can tell that a save started after it, and ignore its answer
  const saveCount = useRef(0);
  // The save that's running, or null
  const saveInFlight = useRef<Promise<boolean> | null>(null);
  // The disk check reads these from a ref, so an edit doesn't restart its timer
  const latest = useRef({ shownText, savedText });
  latest.current = { shownText, savedText };

  useEffect(() => {
    let current = true;
    api.spec(experimentId).then(
      (loaded) => {
        if (!current) return;
        revision.current = loaded.revision;
        setSavedText(JSON.stringify(loaded.spec));
        reset(loaded.spec);
      },
      (error) => current && setLoadError(errorMessage(error)),
    );
    return () => {
      current = false;
    };
  }, [experimentId, reset]);

  /** Replace the spec with the file's version. This is an edit, so undo brings your version back. */
  const takeFileVersion = useCallback(
    (file: SavedSpec) => {
      edit((draft) => {
        const fields: Record<string, unknown> = draft;
        for (const key of Object.keys(fields)) delete fields[key];
        Object.assign(fields, structuredClone(file.spec));
      });
      revision.current = file.revision;
      setSavedText(JSON.stringify(file.spec));
      setConflict(null);
      onReplaced();
    },
    [edit, onReplaced],
  );

  /** Keep your edits. The next save replaces the file's version with them. */
  const keepMine = useCallback((file: SavedSpec) => {
    revision.current = file.revision;
    setSavedText(JSON.stringify(file.spec));
    setConflict(null);
  }, []);

  /** Compare the file with the spec shown, and take its version or ask which to keep. */
  const compareWith = useCallback(
    (file: SavedSpec) => {
      const { shownText, savedText } = latest.current;
      const fileText = JSON.stringify(file.spec);
      const fileUnchanged = file.revision === revision.current || fileText === savedText;
      if (fileUnchanged || fileText === shownText) {
        keepMine(file);
        return;
      }
      const hasEdits = shownText !== savedText;
      if (hasEdits) setConflict(file);
      else takeFileVersion(file);
    },
    [keepMine, takeFileVersion],
  );

  // Check the file on a timer, and when you come back to the window
  useEffect(() => {
    let checking = false;
    const check = async () => {
      const busy = checking || saveInFlight.current !== null;
      if (busy || document.visibilityState !== "visible") return;
      checking = true;
      const savesBefore = saveCount.current;
      try {
        const file = await api.spec(experimentId);
        const savedSince = saveCount.current !== savesBefore;
        if (savedSince) return;
        setMissing(false);
        compareWith(file);
      } catch (error) {
        // Ignore other errors, like the studio restarting. The next check tries again.
        const notFound = error instanceof ApiError && error.status === HTTP_NOT_FOUND;
        if (notFound) setMissing(true);
      } finally {
        checking = false;
      }
    };
    const timer = window.setInterval(check, DISK_CHECK_MS);
    window.addEventListener("focus", check);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", check);
    };
  }, [experimentId, compareWith]);

  const writeFile = useCallback(async (): Promise<boolean> => {
    const current = specRef.current;
    if (!current) return false;
    saveCount.current += 1;
    setSaving(true);
    setSaveError(null);
    try {
      const reply = await api.saveSpec(experimentId, current, revision.current);
      revision.current = reply.revision;
      setSavedText(JSON.stringify(current));
      setConflict(null);
      onSaved(reply.errors);
      return true;
    } catch (error) {
      const fileChanged = error instanceof ApiError && error.status === HTTP_CONFLICT;
      if (!fileChanged) {
        setSaveError(errorMessage(error));
        return false;
      }
      // Ask which version to keep now, rather than at the next check
      try {
        const file = await api.spec(experimentId);
        compareWith(file);
      } catch (readError) {
        setSaveError(errorMessage(readError));
      }
      return false;
    } finally {
      setSaving(false);
    }
  }, [experimentId, specRef, onSaved, compareWith]);

  /** Save the spec, after any save that's still running. Resolves to true if it was saved. */
  const save = useCallback((): Promise<boolean> => {
    const previous = saveInFlight.current ?? Promise.resolve(true);
    const next = previous.then(writeFile).finally(() => {
      if (saveInFlight.current === next) saveInFlight.current = null;
    });
    saveInFlight.current = next;
    return next;
  }, [writeFile]);

  return { loadError, dirty, saving, saveError, save, conflict, takeFileVersion, keepMine, missing };
}

/** Has the browser ask before the page closes with unsaved edits. */
export function useUnsavedWarning(dirty: boolean) {
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);
}
