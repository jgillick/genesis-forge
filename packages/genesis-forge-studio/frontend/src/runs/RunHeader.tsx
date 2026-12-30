import { useState } from "react";
import { api, errorMessage, isActive } from "../shared/api";
import type { Run } from "../shared/api";
import { DeployButton } from "./DeployButton";
import { ResumeButton } from "./ResumeButton";

interface RunHeaderProps {
  run: Run;
  onChange: (run: Run) => void;
  onDeployOpen: () => void;
}

/** The run's status and size, with buttons to open TensorBoard, deploy it, resume it and stop it. */
export function RunHeader({ run, onChange, onDeployOpen }: RunHeaderProps) {
  const [stopping, setStopping] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);
  // The studio exports specs only. Training saves its first checkpoint in the first iteration.
  const canDeploy = run.experiment_kind === "spec" && run.iteration > 0;
  // A code experiment's train.py has no way to go on from a checkpoint
  const canResume = run.experiment_kind === "spec" && !isActive(run) && run.status !== "completed";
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
        {canDeploy && <DeployButton run={run} onOpen={onDeployOpen} />}
        {canResume && <ResumeButton run={run} onResumed={onChange} />}
        {isActive(run) && (
          <button className="button danger" onClick={stop} disabled={stopping}>
            {stopping ? "Stopping…" : stopLabel}
          </button>
        )}
      </div>
    </header>
  );
}
