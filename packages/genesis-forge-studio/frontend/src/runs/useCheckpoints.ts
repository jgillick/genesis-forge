import { useEffect, useState } from "react";
import { api, errorMessage } from "../shared/api";
import type { Checkpoint } from "../shared/api";

/** A run's checkpoints, the latest first. They're null until they load. */
export function useCheckpoints(runId: string) {
  const [checkpoints, setCheckpoints] = useState<Checkpoint[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    api.trainedWith(runId).then(
      (trainedWith) => {
        if (current) setCheckpoints([...trainedWith.checkpoints].reverse());
      },
      (error) => {
        if (current) setError(errorMessage(error));
      },
    );
    return () => {
      current = false;
    };
  }, [runId]);

  return { checkpoints, error };
}
