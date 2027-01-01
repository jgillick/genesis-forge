import type { Experiment } from "../shared/api";

// The arguments the studio passes to a code experiment's train.py. Keep this the same as
// CODE_TRAIN_ARGS in workspace.py, which checks that train.py accepts them.
const CODE_TRAIN_ARGS = "--num_envs, --max_iterations, --device and --exp_name";

/** Shown in place of a run when the experiment has none. */
export function NoRuns({ experiment }: { experiment: Experiment }) {
  return (
    <div className="empty">
      <h2>No runs yet</h2>
      {experiment.unsupported ? (
        <p className="muted">
          The studio can't train it: {experiment.unsupported}.
          {experiment.kind === "code" && ` It passes train.py ${CODE_TRAIN_ARGS}.`}
        </p>
      ) : (
        <p className="muted">Start one with Train, above. Its progress, charts and videos will show here.</p>
      )}
    </div>
  );
}
