import { useState } from "react";
import { api, errorMessage, isActive } from "../shared/api";
import type { Run } from "../shared/api";

interface RunHeaderProps {
  run: Run;
  onChange: (run: Run) => void;
}

/** The run's status and size, with buttons to open TensorBoard and to stop the run. */
export function RunHeader({ run, onChange }: RunHeaderProps) {
  const [stopping, setStopping] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  const stopLabel = run.status === "queued" ? "Cancel" : "Stop";

  const stop = async () => {
    setStopping(true);
    setStopError(null);
    try {
      const stopped = await api.stopRun(run.id);
      onChange(stopped);
    } catch (error) {
      setStopError(errorMessage(error));
    } finally {
      setStopping(false);
    }
  };

  return (
    <header className="run-header">
      <div className="run-heading">
        <span className={`pill status-${run.status}`}>{run.status}</span>
        <h2>Run {run.id}</h2>
        <span className="muted">
          {run.num_envs.toLocaleString()} envs · {run.device.toUpperCase()}
        </span>
      </div>
      <div className="run-actions">
        {stopError && (
          <span className="bad" role="alert">
            Couldn't stop it: {stopError}
          </span>
        )}
        <a className="button secondary" href="/tensorboard/" target="_blank" rel="noreferrer">
          Open TensorBoard ↗
        </a>
        {isActive(run) && (
          <button className="button danger" onClick={stop} disabled={stopping}>
            {stopping ? "Stopping…" : stopLabel}
          </button>
        )}
      </div>
    </header>
  );
}
