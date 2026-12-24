import { useEffect, useState } from "react";
import { api } from "../shared/api";
import type { Run, SpecData, TrainedWith } from "../shared/api";

/** What a run trained with, and the spec as it's saved now. Each is null until it loads, or if it can't. */
export function useTrainedWith(run: Run) {
  const [data, setData] = useState<TrainedWith | null>(null);
  const [savedSpec, setSavedSpec] = useState<SpecData | null>(null);

  // Load again when the run's status changes, since training writes checkpoints. The last reply
  // stays on the page while this loads, so an open panel stays open.
  useEffect(() => {
    let current = true;
    api.trainedWith(run.id).then(
      (reply) => {
        if (current) setData(reply);
      },
      () => undefined,
    );
    if (run.experiment_kind === "spec") {
      api.spec(run.experiment_id).then(
        (reply) => {
          if (current) setSavedSpec(reply.spec);
        },
        () => {
          if (current) setSavedSpec(null);
        },
      );
    }
    return () => {
      current = false;
    };
  }, [run.id, run.experiment_id, run.experiment_kind, run.status]);

  return { data, savedSpec };
}
