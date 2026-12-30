import type { Run } from "../shared/api";
import { progressNote } from "./runText";
import { StageList } from "./Stages";
import type { Stage } from "./Stages";

/** The stages a run goes through before its first iteration, which can take minutes. */
function runStages(run: Run): Stage[] {
  return [
    { id: "loading", label: "Loading Genesis and PyTorch" },
    {
      id: "building",
      label: "Building the environment",
      hint: "Genesis compiles its simulator the first time, which can take a few minutes.",
    },
    {
      id: "first_iteration",
      label: "Running the first iteration",
      hint: `Each of the ${run.num_envs.toLocaleString()} robots tries the task, then the policy learns from how they did.`,
    },
  ];
}

/** How many iterations are done. Before the first one, it also lists the stages of starting up. */
export function RunProgress({ run }: { run: Run }) {
  const total = run.total_iterations ?? run.max_iterations;
  const fraction = total ? Math.min(run.iteration / total, 1) : 0;
  const stage = run.status === "running" ? run.stage : null;

  return (
    <>
      <div
        className={`progress${stage ? " waiting" : ""}`}
        role="progressbar"
        aria-label="Iterations"
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={run.iteration}
      >
        <div className={`progress-fill status-${run.status}`} style={{ width: `${fraction * 100}%` }} />
      </div>
      <div className="progress-text">
        <span>
          Iteration <strong>{run.iteration.toLocaleString()}</strong> of {total.toLocaleString()}
          {run.iteration_sec != null && (
            <span className="muted" title="How long the latest iteration took">
              {` · ${run.iteration_sec.toFixed(2)}s per iteration`}
            </span>
          )}
        </span>
        <span className="muted">{progressNote(run)}</span>
      </div>
      {stage && <StageList stages={runStages(run)} current={stage} since={run.stage_at} />}
    </>
  );
}
