// The experiment that was open last in each workspace, so the studio opens to it next time

const storageKey = (workspace: string) => `gf-studio.last-experiment:${workspace}`;

/** The id of the experiment that was open last. It may have been deleted since. */
export function lastExperiment(workspace: string): string | null {
  try {
    return localStorage.getItem(storageKey(workspace));
  } catch {
    return null;
  }
}

export function rememberExperiment(workspace: string, experimentId: string) {
  try {
    localStorage.setItem(storageKey(workspace), experimentId);
  } catch {
    // The browser blocks storage, so the studio opens to the first experiment next time
  }
}
