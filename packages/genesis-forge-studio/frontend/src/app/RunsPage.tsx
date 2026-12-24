import { RunView } from "../runs/RunView";
import type { Experiment, Run } from "../shared/api";
import { NoRuns } from "./NoRuns";
import { RunTabs } from "./RunTabs";

interface RunsPageProps {
  experiment: Experiment;
  runs: Run[];
  /** The run to show. Undefined when there are none. */
  selectedRun: Run | undefined;
  /** Whether closing this page stops the run that's training */
  closingStopsTraining: boolean;
  onSelect: (id: string) => void;
  onRunChange: (run: Run) => void;
}

/** An experiment's runs, with one of them open. */
export function RunsPage({
  experiment,
  runs,
  selectedRun,
  closingStopsTraining,
  onSelect,
  onRunChange,
}: RunsPageProps) {
  if (!selectedRun) return <NoRuns experiment={experiment} />;
  return (
    <>
      <RunTabs runs={runs} selectedId={selectedRun.id} onSelect={onSelect} />
      {closingStopsTraining && <p className="muted small">Closing this window stops the run that's training.</p>}
      <RunView
        key={selectedRun.id}
        initial={selectedRun}
        onChange={onRunChange}
        // Select this run, so a newer one doesn't take its place and close the dialog
        onDeployOpen={() => onSelect(selectedRun.id)}
      />
    </>
  );
}
