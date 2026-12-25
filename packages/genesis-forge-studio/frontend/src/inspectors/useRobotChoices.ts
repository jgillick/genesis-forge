import { useEffect, useState } from "react";
import { api } from "../shared/api";
import type { RobotChoices } from "../shared/api";
import { useLatestRequest } from "../shared/useLatestRequest";

export const NO_CHOICES: RobotChoices = { built_in: [], bundled: [], workspace: [] };

/** The robots you can pick, or null while they load, and a function that loads them again. */
export function useRobotChoices(experimentId: string) {
  const [choices, setChoices] = useState<RobotChoices | null>(null);

  const startLoading = useLatestRequest();
  const load = async () => {
    const isLatest = startLoading();
    const loaded = await api.robots(experimentId).catch(() => NO_CHOICES);
    const stillWanted = isLatest();
    if (stillWanted) setChoices(loaded);
  };
  useEffect(() => {
    load();
    // load is a new function on each render, and only depends on the experiment
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [experimentId]);

  return { choices, reload: load };
}
