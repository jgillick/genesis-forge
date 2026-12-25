import { useEffect, useState } from "react";
import { api } from "../shared/api";
import type { Run, Scalars, TagGroup } from "../shared/api";

// The charts to show before the server says which metrics the run logs
const FIRST_TRAINING_TAGS = ["Training/mean_reward", "Training/mean_episode_length"];

/**
 * The metrics a run has logged. `groups` has the tags of them all. `scalars` only has the points of
 * the training tags, unless `showAll` is true.
 */
export function useRunScalars(run: Run, showAll: boolean) {
  const [trainingTags, setTrainingTags] = useState<string[]>(FIRST_TRAINING_TAGS);
  const [groups, setGroups] = useState<TagGroup[]>([]);
  const [scalars, setScalars] = useState<Scalars>({});

  // Load the scalars again whenever an iteration finishes, and once more when the run ends
  useEffect(() => {
    let cancelled = false;
    const loadScalars = async () => {
      try {
        const tags = await api.tags(run.id);
        if (cancelled) return;
        setTrainingTags(tags.training);
        setGroups(tags.groups);
        // Without a list of tags, the server sends every scalar
        const wantedTags = showAll ? undefined : tags.training;
        const values = await api.scalars(run.id, wantedTags);
        if (cancelled) return;
        // Keep the other metrics' scalars, so they show at once if the user turns them on again
        setScalars((current) => (showAll ? values : { ...current, ...values }));
      } catch {
        // The run may not have written any events yet
      }
    };
    loadScalars();
    return () => {
      cancelled = true;
    };
  }, [run.id, run.iteration, run.status, showAll]);

  return { trainingTags, groups, scalars };
}
