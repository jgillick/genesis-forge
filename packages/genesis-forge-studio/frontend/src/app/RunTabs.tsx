import { fromEpochSeconds, isActive } from "../shared/api";
import type { Run } from "../shared/api";

interface RunTabsProps {
  runs: Run[];
  selectedId?: string;
  onSelect: (id: string) => void;
}

/** A button for each of the experiment's runs, with when it was started and how far it is. */
export function RunTabs({ runs, selectedId, onSelect }: RunTabsProps) {
  return (
    <div className="run-tabs" role="group" aria-label="Runs">
      {runs.map((run) => {
        const isSelected = run.id === selectedId;
        const created = fromEpochSeconds(run.created_at).toLocaleString(undefined, {
          dateStyle: "short",
          timeStyle: "short",
        });
        return (
          <button
            key={run.id}
            aria-pressed={isSelected}
            className={`run-tab${isSelected ? " selected" : ""}`}
            onClick={() => onSelect(run.id)}
          >
            <span
              className={`dot status-${run.status}${isActive(run) ? " pulse" : ""}`}
              role="img"
              aria-label={run.status}
              title={run.status}
            />
            <span>{created}</span>
            <span className="muted">
              {run.iteration}/{run.total_iterations ?? run.max_iterations}
            </span>
          </button>
        );
      })}
    </div>
  );
}
