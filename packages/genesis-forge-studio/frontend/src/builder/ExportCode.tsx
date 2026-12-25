// Exports a spec as a Python project, for changes that only code can make. The server exports the
// saved spec, so edits have to be saved first.
import { KeyboardEvent, useEffect, useState } from "react";
import { api, errorMessage, type ExportResult } from "../shared/api";
import { NO_AUTOFILL } from "../forms/autofill";

// Part of the server's error when the folder has a project in it, from studio.py
const FOLDER_TAKEN = "already has a project";

interface ExportCodeProps {
  experimentId: string;
  /** Whether there are unsaved edits, which the exported code wouldn't have */
  dirty: boolean;
  /** How many problems the spec has, which the exported code would have too */
  problems: number;
  /** Open the code experiment the export made */
  onOpen: (experimentId: string) => void;
  onClose: () => void;
}

/** Why the spec can't be exported yet, or null if it can. */
function blockedReason(dirty: boolean, problems: number): string | null {
  if (dirty) return "Save first: it's the saved spec that's written out.";
  if (problems) return "Fix the problems first: the code would have them too.";
  return null;
}

export function ExportCode({ experimentId, dirty, problems, onOpen, onClose }: ExportCodeProps) {
  const [folder, setFolder] = useState("");
  // Whether the folder already has a project in it
  const [taken, setTaken] = useState(false);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExportResult | null>(null);

  useEffect(() => {
    api.exportFolder(experimentId).then(
      (suggested) => {
        setFolder(suggested.folder);
        setTaken(suggested.exists);
      },
      (error) => setError(errorMessage(error)),
    );
  }, [experimentId]);

  const exportSpec = async () => {
    setBusy(true);
    setError(null);
    try {
      const exported = await api.exportSpec(experimentId, folder, replace);
      setResult(exported);
    } catch (error) {
      const message = errorMessage(error);
      setError(message);
      // `taken` was only known for the suggested folder, and the user may have typed another
      const isTaken = message.includes(FOLDER_TAKEN);
      if (isTaken) setTaken(true);
    } finally {
      setBusy(false);
    }
  };

  const blocked = blockedReason(dirty, problems);
  const onFolderKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Enter" && !blocked && folder) exportSpec();
  };
  const onPopoverKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Escape") return;
    // Stops the builder from closing its inspector as well
    event.preventDefault();
    onClose();
  };
  // The Replace checkbox already says that the folder is taken, so don't show that error too
  const shownError = taken && error?.includes(FOLDER_TAKEN) ? null : error;
  const exportedExperimentId = result?.experiment_id;

  return (
    // Esc closes the popover from anything in it
    // eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions
    <div className="popover export-code" role="dialog" aria-label="Export to code" onKeyDown={onPopoverKeyDown}>
      <h3>Export to code</h3>
      <p className="muted">
        Writes the spec as a project of plain Python, like the examples: <span className="mono">environment.py</span>,{" "}
        <span className="mono">train.py</span> and <span className="mono">eval.py</span>. The code doesn't read the
        spec, so from then on it's the code you change.
      </p>
      {result ? (
        <>
          <p>
            Written to <span className="mono">{result.folder}</span>: {result.files.join(", ")}.
          </p>
          <div className="export-code-actions">
            {exportedExperimentId && (
              <button className="button primary" onClick={() => onOpen(exportedExperimentId)}>
                Open it
              </button>
            )}
            <button className="button ghost" onClick={onClose}>
              Close
            </button>
          </div>
        </>
      ) : (
        <>
          <label className="export-code-folder">
            <span>Folder</span>
            <input
              className="input mono"
              value={folder}
              onChange={(event) => {
                setFolder(event.target.value);
                setTaken(false);
                setReplace(false);
                setError(null);
              }}
              onKeyDown={onFolderKeyDown}
              spellCheck={false}
              autoFocus
              {...NO_AUTOFILL}
            />
          </label>
          <p className="muted small">Relative to the workspace, unless it starts with /.</p>
          {taken && (
            <label className="export-code-replace">
              <input type="checkbox" checked={replace} onChange={(event) => setReplace(event.target.checked)} />
              Replace the files already there
            </label>
          )}
          {blocked && <p className="small">{blocked}</p>}
          {shownError && <p className="bad small">{shownError}</p>}
          <div className="export-code-actions">
            <button
              className="button primary"
              onClick={exportSpec}
              disabled={busy || blocked !== null || !folder || (taken && !replace)}
            >
              {busy ? "Writing…" : "Export"}
            </button>
            <button className="button ghost" onClick={onClose}>
              Cancel
            </button>
          </div>
        </>
      )}
    </div>
  );
}
