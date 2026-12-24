// The spec's file: loading it, saving to it, and noticing when something else changes it
import { MutableRefObject, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, errorMessage } from "./api";
import type { SavedSpec, SpecData, SpecProblem } from "./api";
import type { SpecEdit } from "./useSpecHistory";

// How often an open spec is compared with its file, which an AI assistant may have changed
const DISK_CHECK_MS = 2000;

interface SpecFileOptions {
  experimentId: string;
  spec: SpecData | null;
  /** The newest spec, which can be a render ahead of `spec` */
  specRef: MutableRefObject<SpecData | null>;
  /** Show a spec just read, with nothing to undo */
  reset: (spec: SpecData) => void;
  edit: SpecEdit;
  /** The spec was saved, with these problems in it */
  onSaved: (problems: SpecProblem[]) => void;
  /** The file's version replaced the spec that was shown */
  onReplaced: () => void;
}

export function useSpecFile({ experimentId, spec, specRef, reset, edit, onSaved, onReplaced }: SpecFileOptions) {
  // The spec as it is in the file, as JSON
  const [saved, setSaved] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  // The file's version, when something else changed it while you had edits of your own
  const [conflict, setConflict] = useState<SavedSpec | null>(null);
  // True when the file was moved or deleted, or can't be read as a spec anymore
  const [missing, setMissing] = useState(false);

  const text = useMemo(() => (spec ? JSON.stringify(spec) : ""), [spec]);
  const dirty = spec !== null && text !== saved;

  // The version of the file that the edits were made to
  const revision = useRef("");
  // Counts the saves, so a check that was sent before one can tell its answer is old
  const saveCount = useRef(0);
  const saveInFlight = useRef<Promise<boolean> | null>(null);
  // Read by the disk check, which shouldn't start over with every edit
  const latest = useRef({ text, saved });
  latest.current = { text, saved };

  useEffect(() => {
    let current = true;
    api.spec(experimentId).then(
      (loaded) => {
        if (!current) return;
        revision.current = loaded.revision;
        setSaved(JSON.stringify(loaded.spec));
        reset(loaded.spec);
      },
      (error) => current && setLoadError(errorMessage(error)),
    );
    return () => {
      current = false;
    };
  }, [experimentId, reset]);

  /** Show the file's version. It's made as an edit, so undo goes back to what you had. */
  const takeFileVersion = useCallback(
    (file: SavedSpec) => {
      edit((draft) => {
        const fields = draft as unknown as Record<string, unknown>;
        for (const key of Object.keys(fields)) delete fields[key];
        Object.assign(fields, structuredClone(file.spec));
      });
      revision.current = file.revision;
      setSaved(JSON.stringify(file.spec));
      setConflict(null);
      onReplaced();
    },
    [edit, onReplaced],
  );

  /** Keep your edits. The next save replaces the file's version with them. */
  const keepMine = useCallback((file: SavedSpec) => {
    revision.current = file.revision;
    setSaved(JSON.stringify(file.spec));
    setConflict(null);
  }, []);

  /** Compare the file with the spec shown, and take its version or ask which to keep. */
  const compareWith = useCallback(
    (file: SavedSpec) => {
      const shown = latest.current;
      const fileText = JSON.stringify(file.spec);
      const unchanged = file.revision === revision.current || fileText === shown.saved;
      if (unchanged || fileText === shown.text) {
        keepMine(file);
        return;
      }
      const hasEdits = shown.text !== shown.saved;
      if (hasEdits) setConflict(file);
      else takeFileVersion(file);
    },
    [keepMine, takeFileVersion],
  );

  // An AI assistant connected to the studio saves specs to their files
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
        // Any other error, like the studio restarting, may be over by the next check
        const notFound = error instanceof ApiError && error.status === 404;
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
      setSaved(JSON.stringify(current));
      setConflict(null);
      onSaved(reply.errors);
      return true;
    } catch (error) {
      const fileChanged = error instanceof ApiError && error.status === 409;
      if (!fileChanged) {
        setSaveError(errorMessage(error));
        return false;
      }
      // Ask which version to keep now, rather than at the next check
      try {
        compareWith(await api.spec(experimentId));
      } catch (readError) {
        setSaveError(errorMessage(readError));
      }
      return false;
    } finally {
      setSaving(false);
    }
  }, [experimentId, specRef, onSaved, compareWith]);

  /** Save the spec, after any save that's still going. True if it was saved. */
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
