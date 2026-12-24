// The parts of the URL hash that say which experiment, run and view are open
import { hashParams, setHash } from "./nav";

export type View = "build" | "runs";
export const VIEWS: View[] = ["build", "runs"];

/** What the URL hash says is open, so a reload or a shared link opens the same run. */
export function readHash(): { experiment?: string; run?: string; view?: View } {
  const params = hashParams();
  return {
    experiment: params.get("experiment") ?? undefined,
    run: params.get("run") ?? undefined,
    view: params.get("view") === "runs" ? "runs" : undefined,
  };
}

export function writeHash(experiment?: string, run?: string, view?: View) {
  const oldParams = hashParams();
  const params = new URLSearchParams();
  if (experiment) params.set("experiment", experiment);
  // The builder is the default view, so only the runs view is written
  if (experiment && view === "runs") {
    params.set("view", view);
    if (run) params.set("run", run);
  }
  // The builder writes `item` to the URL to record what's open. Keep it while the runs are
  // shown, so the builder reopens it. Drop it when the experiment changes, because the item
  // belongs to the old spec.
  const item = oldParams.get("item");
  const sameExperiment = oldParams.get("experiment") === experiment;
  if (item && sameExperiment) params.set("item", item);
  setHash(params);
}
