// Writing the spec out as Python: the way out of a spec, for what only code can express.
// What's exported is the saved spec, so edits have to be saved first.
import { useEffect, useState } from "react";
import { api, errorMessage, type ExportResult } from "./api";
import { NO_AUTOFILL } from "./inputs";

interface ExportCodeProps {
  experimentId: string;
  /** Whether there are edits that aren't saved, which wouldn't be in the code */
  dirty: boolean;
  /** Whether the spec has problems, which the code would have too */
  problems: number;
  /** Open the code experiment the export made */
  onOpen: (experimentId: string) => void;
  onClose: () => void;
}

export function ExportCode({ experimentId, dirty, problems, onOpen, onClose }: ExportCodeProps) {
  const [folder, setFolder] = useState("");
  const [taken, setTaken] = useState(false);
  const [replace, setReplace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ExportResult | null>(null);

  useEffect(() => {
    api.exportFolder(experimentId).then(
      (r) => {
        setFolder(r.folder);
        setTaken(r.exists);
      },
      (e) => setError(errorMessage(e)),
    );
  }, [experimentId]);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.exportSpec(experimentId, folder, replace));
    } catch (e) {
      const message = errorMessage(e);
      setError(message);
      // The folder typed may be one that's taken, which the default wasn't
      if (message.includes("already has a project")) setTaken(true);
    } finally {
      setBusy(false);
    }
  };

  const blocked = dirty
    ? "Save first: it's the saved spec that's written out."
    : problems
      ? "Fix the problems first: the code would have them too."
      : null;

  return (
    <div className="popover export-code" role="dialog" aria-label="Export to code">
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
            {result.experiment_id && (
              <button className="button primary" onClick={() => onOpen(result.experiment_id!)}>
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
              onChange={(e) => {
                setFolder(e.target.value);
                setTaken(false);
                setReplace(false);
                setError(null);
              }}
              onKeyDown={(e) => e.key === "Enter" && !blocked && folder && run()}
              spellCheck={false}
              autoFocus
              {...NO_AUTOFILL}
            />
          </label>
          <p className="muted small">Relative to the workspace, unless it starts with /.</p>
          {taken && (
            <label className="export-code-replace">
              <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
              Replace the files already there
            </label>
          )}
          {blocked && <p className="small">{blocked}</p>}
          {error && !(taken && error.includes("already has a project")) && <p className="bad small">{error}</p>}
          <div className="export-code-actions">
            <button
              className="button primary"
              onClick={run}
              disabled={busy || !!blocked || !folder || (taken && !replace)}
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
