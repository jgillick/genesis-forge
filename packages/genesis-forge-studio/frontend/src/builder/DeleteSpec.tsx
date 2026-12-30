import { useEffect, useState } from "react";
import { api, errorMessage } from "../shared/api";
import { Dialog } from "../shared/Dialog";
import { WarningIcon } from "../shared/WarningIcon";
import { countText } from "../shared/words";
import { useBuilder } from "./BuilderContext";

interface DeleteSpecProps {
  /** Called once it's all in the trash */
  onDeleted: () => void;
  onClose: () => void;
}

/** Asks before moving the spec's file to the trash, and whether its runs should go too. */
export function DeleteSpec({ onDeleted, onClose }: DeleteSpecProps) {
  const { experimentId, spec } = useBuilder();
  const [runCount, setRunCount] = useState(0);
  const [withRuns, setWithRuns] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // A spec experiment's id is "spec:" and then the path of its file
  const file = experimentId.replace(/^spec:/, "");

  useEffect(() => {
    api.runs(experimentId).then(
      (runs) => setRunCount(runs.length),
      (error) => setError(errorMessage(error)),
    );
  }, [experimentId]);

  const moveToTrash = async () => {
    setDeleting(true);
    setError(null);
    try {
      await api.deleteSpec(experimentId, withRuns);
      onDeleted();
    } catch (error) {
      setError(errorMessage(error));
      setDeleting(false);
    }
  };

  const runs = countText(runCount, "past run");
  const deletesRuns = withRuns && runCount > 0;
  return (
    <Dialog label={`Delete ${spec.name}?`} className="delete-spec" onClose={onClose} busy={deleting}>
      <header className="modal-head">
        <h3>
          <WarningIcon />
          Delete {spec.name}?
        </h3>
      </header>
      <div className="banner error">
        <strong>
          {deletesRuns ? "This deletes the experiment and everything it trained." : "This deletes the experiment."}
        </strong>{" "}
        You can only get it back from your computer's trash, until you empty it.
      </div>
      {runCount > 0 && (
        <label className={`delete-runs${withRuns ? " checked" : ""}`}>
          <input type="checkbox" checked={withRuns} onChange={(event) => setWithRuns(event.target.checked)} />
          <span>
            Also delete its {runs}
            <span className="muted small">
              The trained policies, videos, charts, logs, and anything you exported for a robot. If you keep them, the
              studio won't show them without the experiment.
            </span>
          </span>
        </label>
      )}
      <p className="muted small">
        The experiment's file is <span className="mono">{file}</span>. Your robot files and Python code are kept, since
        other experiments can use them.
      </p>
      {error && (
        <p className="bad" role="alert">
          {error}
        </p>
      )}
      <div className="row-actions">
        <button className="button secondary" onClick={onClose} disabled={deleting}>
          Cancel
        </button>
        <button className="button danger-solid" onClick={moveToTrash} disabled={deleting}>
          {deletesRuns ? `Delete it and its ${runs}` : "Delete experiment"}
        </button>
      </div>
    </Dialog>
  );
}
