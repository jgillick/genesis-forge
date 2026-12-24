import { useState } from "react";
import type { Run, Scalars, TagGroup } from "../shared/api";
import { Chart } from "./Chart";
import { shortTag } from "./runText";
import { useRunScalars } from "./useRunScalars";

const SMALL_CHART_HEIGHT_PX = 140;

// Short names for the two charts shown by default
const TRAINING_TITLES: Record<string, string> = {
  "Train/mean_reward": "Mean reward",
  "Train/mean_episode_length": "Mean episode length",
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
            <Chart key={tag} title={TRAINING_TITLES[tag] ?? tag} points={scalars[tag]} />
          ))}
        </div>
      )}
    </>
  );
}

/** A chart for every metric the run logs, in groups. */
function AllMetrics({ groups, scalars }: { groups: TagGroup[]; scalars: Scalars }) {
  if (!groups.length) return <p className="muted">No metrics yet. They appear after the first iteration.</p>;
  return (
    <>
      {groups.map((group) => (
        <div key={group.name} className="metric-group">
          <h4>{group.name}</h4>
          <div className="chart-grid small">
            {group.tags.map((tag) => (
              <Chart key={tag} title={shortTag(tag, group.name)} points={scalars[tag]} height={SMALL_CHART_HEIGHT_PX} />
            ))}
          </div>
        </div>
      ))}
    </>
  );
}
