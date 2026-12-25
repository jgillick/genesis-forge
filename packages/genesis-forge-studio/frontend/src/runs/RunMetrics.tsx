import { useState } from "react";
import type { Run, Scalars, TagGroup } from "../shared/api";
import { Chart } from "./Chart";
import { shortTag } from "./runText";
import { useCollapsedGroups } from "./useCollapsedGroups";
import { useRunScalars } from "./useRunScalars";

const SMALL_CHART_HEIGHT_PX = 180;

// Short names for the two charts shown by default. The group before the metric's name is left out,
// since it depends on the version of rsl_rl.
const TRAINING_TITLES: Record<string, string> = {
  mean_reward: "Mean reward",
  mean_episode_length: "Mean episode length",
};

/** Charts of the run's reward and episode length, or of every metric it logs. */
export function RunMetrics({ run }: { run: Run }) {
  const [showAll, setShowAll] = useState(false);
  const { trainingTags, groups, scalars } = useRunScalars(run, showAll);
  const metricCount = groups.reduce((count, group) => count + group.tags.length, 0);

  return (
    <>
      <div className="section-bar">
        <h3>{showAll ? "All metrics" : "Training"}</h3>
        <label className="toggle">
          <input type="checkbox" checked={showAll} onChange={(event) => setShowAll(event.target.checked)} />
          Show all metrics{metricCount ? ` (${metricCount})` : ""}
        </label>
      </div>

      {showAll ? (
        <AllMetrics groups={groups} scalars={scalars} />
      ) : (
        <div className="chart-grid">
          {trainingTags.map((tag) => (
            <Chart key={tag} title={TRAINING_TITLES[tag.split("/")[1]] ?? tag} points={scalars[tag]} />
          ))}
        </div>
      )}
    </>
  );
}

/** A chart for every metric the run logs, in groups that can be collapsed. */
function AllMetrics({ groups, scalars }: { groups: TagGroup[]; scalars: Scalars }) {
  const { collapsed, toggle } = useCollapsedGroups();
  if (!groups.length) return <p className="muted">No metrics yet. They appear after the first iteration.</p>;
  return (
    <>
      {groups.map((group) => (
        <MetricGroup
          key={group.name}
          group={group}
          scalars={scalars}
          open={!collapsed.includes(group.name)}
          onToggle={() => toggle(group.name)}
        />
      ))}
    </>
  );
}

interface MetricGroupProps {
  group: TagGroup;
  scalars: Scalars;
  open: boolean;
  onToggle: () => void;
}

function MetricGroup({ group, scalars, open, onToggle }: MetricGroupProps) {
  return (
    <div className={`metric-group${open ? " open" : ""}`}>
      <h4>
        <button className="metric-group-toggle" onClick={onToggle} aria-expanded={open}>
          <span className="metric-group-caret" aria-hidden>
            {"▶\uFE0E"}
          </span>
          {group.name}
          {!open && <span className="muted">({group.tags.length})</span>}
        </button>
      </h4>
      {open && (
        <div className="chart-grid small">
          {group.tags.map((tag) => (
            <Chart key={tag} title={shortTag(tag, group.name)} points={scalars[tag]} height={SMALL_CHART_HEIGHT_PX} />
          ))}
        </div>
      )}
    </div>
  );
}
