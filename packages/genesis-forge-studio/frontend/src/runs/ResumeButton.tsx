import { useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Run } from "../shared/api";
import { useCheckpoints } from "./useCheckpoints";

interface ResumeButtonProps {
  /** A run that ended before its last iteration */
  run: Run;
  onResumed: (run: Run) => void;
}

/** Goes on with a run from its latest checkpoint. There's no button if the run hasn't saved one. */
export function ResumeButton({ run, onResumed }: ResumeButtonProps) {
  const { checkpoints } = useCheckpoints(run.id);
  const [resuming, setResuming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latest = checkpoints?.[0];
  const hasMoreToTrain = latest !== undefined && latest.iteration + 1 < run.max_iterations;
  if (!hasMoreToTrain) return null;

  const resume = async () => {
    setResuming(true);
    setError(null);
    try {
      const resumed = await api.resumeRun(run.id);
      onResumed(resumed);
    } catch (error) {
      setError(errorMessage(error));
      setResuming(false);
    }
  };

  return (
    <>
      {error && (
        <span className="bad" role="alert">
          Couldn't resume it: {error}
        </span>
      )}
      <button
        className="button secondary"
        onClick={resume}
        disabled={resuming}
        title={`Goes on from its latest checkpoint, at iteration ${latest.iteration.toLocaleString()}, with the settings the run started with, and your Python code and robot files as they are now`}
      >
        {resuming ? "Resuming…" : "Resume"}
      </button>
    </>
  );
}
