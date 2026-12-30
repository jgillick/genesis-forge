// Exports a run's policy for a robot, and downloads it
import { useState } from "react";
import type { FormEvent } from "react";
import type { Run } from "../shared/api";
import { CrossIcon } from "../shared/CrossIcon";
import { Dialog } from "../shared/Dialog";
import { CheckpointSelect } from "./CheckpointSelect";
import { DeployContentsChoice } from "./DeployContentsChoice";
import { DeployResult } from "./DeployResult";
import { useCheckpoints } from "./useCheckpoints";
import { useDeploy } from "./useDeploy";
import { useDeployContents } from "./useDeployContents";

interface DeployDialogProps {
  run: Run;
  onClose: () => void;
}

export function DeployDialog({ run, onClose }: DeployDialogProps) {
  const { checkpoints, error: checkpointsError } = useCheckpoints(run.id);
  const [pickedCheckpoint, setPickedCheckpoint] = useState<string | null>(null);
  const { contents, pickContents } = useDeployContents();
  const { deploy, busy, error: deployError, download } = useDeploy(run.id);

  // The latest checkpoint, unless another is picked
  const checkpoint = pickedCheckpoint ?? checkpoints?.[0]?.file;
  const hasNoCheckpoint = checkpoints?.length === 0;
  const error = checkpointsError ?? deployError;

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (checkpoint) deploy(checkpoint, contents);
  };

  return (
    <Dialog label="Deploy to a robot" className="deploy" onClose={onClose}>
      <header className="modal-head">
        <h3>Deploy to a robot</h3>
        <button className="icon-button" aria-label="Close" onClick={onClose}>
          <CrossIcon />
        </button>
      </header>
      <form className="deploy-form" onSubmit={onSubmit}>
        <DeployContentsChoice value={contents} disabled={busy} onChange={pickContents} />
        {checkpoint && checkpoints && (
          <CheckpointSelect
            checkpoints={checkpoints}
            value={checkpoint}
            disabled={busy}
            onChange={setPickedCheckpoint}
          />
        )}
        {hasNoCheckpoint && <p className="muted small">This run hasn't saved a checkpoint yet.</p>}
        <button className="button primary" type="submit" disabled={busy || !checkpoint}>
          {busy ? "Preparing the download…" : "Download"}
        </button>
        {busy && (
          <p className="muted small" role="status">
            Building the environment and checking the exported policy against the trained one. This can take a minute.
          </p>
        )}
        {error && (
          <p className="bad small deploy-error" role="alert">
            {error}
          </p>
        )}
      </form>
      {download && <DeployResult download={download} />}
    </Dialog>
  );
}
