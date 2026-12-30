import type { Experiment } from "../shared/api";

interface ExperimentListProps {
  heading: string;
  experiments: Experiment[];
  selectedId?: string;
  onPick: (id: string) => void;
}

/** One kind of experiment in the picker's menu. Shows nothing when there are none. */
export function ExperimentList({ heading, experiments, selectedId, onPick }: ExperimentListProps) {
  if (!experiments.length) return null;
  return (
    <div className="nav-group">
      <div className="nav-heading">{heading}</div>
      {experiments.map((experiment) => {
        const isSelected = experiment.id === selectedId;
        // An id is the experiment's kind and its path in the workspace, like "spec:specs/go2-walk"
        const relativePath = experiment.id.slice(experiment.id.indexOf(":") + 1);
        const sharesName = experiments.some(({ id, name }) => name === experiment.name && id !== experiment.id);
        return (
          <button
            key={experiment.id}
            className={`nav-item${isSelected ? " selected" : ""}${experiment.unsupported ? " disabled" : ""}`}
            aria-current={isSelected || undefined}
            title={experiment.unsupported ?? experiment.path}
            onClick={() => onPick(experiment.id)}
          >
            <span className="nav-name">{experiment.name}</span>
            {/* The name is enough, unless two have the same one */}
            {sharesName && <span className="nav-path">{relativePath}</span>}
          </button>
        );
      })}
    </div>
  );
}
