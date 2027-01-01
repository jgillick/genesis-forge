// What a run trained with: its spec and how the spec has changed since, its seed, the code it
// ran, its checkpoints and where its files are
import { Fragment, useState } from "react";
import type { Run } from "../shared/api";
import { JsonView } from "../builder/JsonView";
import { useCopy } from "../shared/useCopy";
import { CodeVersion } from "./CodeVersion";
import { CopyRow } from "./CopyRow";
import { SpecChangesDialog } from "./SpecChangesDialog";
import { specChanges } from "./specChanges";
import { quoteForShell, specComparison, summaryText } from "./trainedWithText";
import { useTrainedWith } from "./useTrainedWith";

/** A panel that opens to show what a run trained with. */
export function TrainedWith({ run }: { run: Run }) {
  const { data, savedSpec } = useTrainedWith(run);
  const [viewingSpec, setViewingSpec] = useState(false);
  const [viewingChanges, setViewingChanges] = useState(false);
  const { copy, copyLabel } = useCopy<"directory" | "command">();

  if (!data) return null;
  const changes = data.spec && savedSpec ? specChanges(data.spec, savedSpec) : null;
  const hasChanges = changes !== null && changes.length > 0;
  const command = run.command.map(quoteForShell).join(" ");

  return (
    <details className="trained-with">
      <summary>
        <span className="trained-with-title">Trained with</span>
        <span className="muted">{summaryText(data, changes)}</span>
      </summary>

      <dl className="trained-with-list">
        {data.spec && (
          <>
            <dt>Experiment</dt>
            <dd>
              <div className="trained-with-row">
                <span>{specComparison(changes)}</span>
                {hasChanges && (
                  <button className="button secondary small" onClick={() => setViewingChanges(true)}>
                    View changes
                  </button>
                )}
                <button className="button secondary small" onClick={() => setViewingSpec(true)}>
                  View as trained
                </button>
              </div>
            </dd>
          </>
        )}

        <dt>Settings</dt>
        <dd>
          {run.num_envs.toLocaleString()} envs · {run.max_iterations.toLocaleString()} iterations ·{" "}
          {run.device.toUpperCase()}
          {data.seed != null && ` · seed ${data.seed}`}
        </dd>

        {data.git.map((repository) => (
          <Fragment key={repository.name}>
            <dt>{data.git.length > 1 ? `Code (${repository.name})` : "Code"}</dt>
            <dd>
              <CodeVersion repository={repository} />
            </dd>
          </Fragment>
        ))}

        {data.checkpoints.length > 0 && (
          <>
            <dt>Checkpoints</dt>
            <dd className="mono">{data.checkpoints.map((checkpoint) => checkpoint.file).join(", ")}</dd>
          </>
        )}

        <dt>Log directory</dt>
        <dd>
          <CopyRow
            text={data.log_dir}
            buttonLabel={copyLabel("directory", "Copy")}
            onCopy={() => copy("directory", data.log_dir)}
          />
        </dd>

        <dt>Command</dt>
        <dd>
          <CopyRow text={command} buttonLabel={copyLabel("command", "Copy")} onCopy={() => copy("command", command)} />
        </dd>
      </dl>

      {viewingChanges && hasChanges && <SpecChangesDialog changes={changes} onClose={() => setViewingChanges(false)} />}
      {viewingSpec && data.spec && (
        <JsonView
          spec={data.spec}
          file={`spec.json, as run ${run.id} trained it`}
          selection={null}
          dirty={false}
          note="Read only. This run copied the experiment into its log directory when it started."
          onClose={() => setViewingSpec(false)}
        />
      )}
    </details>
  );
}
