// What a run trained with: its spec and how the spec has changed since, its seed, the code it
// ran, its checkpoints and where its files are
import { Fragment, useEffect, useState } from "react";
import { api, Run, SpecData, TrainedWith as TrainedWithData } from "../shared/api";
import { JsonView } from "../builder/JsonView";
import { isPlainObject } from "../shared/spec";

// How many spec changes to list. The rest are only counted.
const MAX_CHANGES_LISTED = 12;
// How long a Copy button says whether it worked
const COPIED_MESSAGE_MS = 1500;
const SHORT_COMMIT_LENGTH = 7;

type Repository = TrainedWithData["git"][number];

interface SpecChange {
  /** Where the value is, like "managers.rewards.args.cfg.height.weight" */
  path: string;
  before: unknown;
  after: unknown;
}

/** A spec with its managers in a dict by id, rather than in a list. */
const withManagersById = (spec: SpecData) => ({
  ...spec,
  managers: Object.fromEntries(spec.managers.map((manager) => [manager.id, manager])),
});

/**
 * The values that differ between two specs. Managers are compared by id rather than by position,
 * so adding one doesn't make every manager after it a change.
 */
function specChanges(before: SpecData, after: SpecData): SpecChange[] {
  const found: SpecChange[] = [];
  const compare = (old: unknown, updated: unknown, path: string) => {
    const areObjects = isPlainObject(old) && isPlainObject(updated);
    if (areObjects) {
      const keys = new Set([...Object.keys(old), ...Object.keys(updated)]);
      for (const key of keys) {
        const keyPath = path ? `${path}.${key}` : key;
        compare(old[key], updated[key], keyPath);
      }
      return;
    }
    const isSame = JSON.stringify(old) === JSON.stringify(updated);
    if (!isSame) found.push({ path, before: old, after: updated });
  };
  compare(withManagersById(before), withManagersById(after), "");
  return found;
}

const valueText = (value: unknown) => (value === undefined ? "—" : JSON.stringify(value));

/** A count with its noun, like "1 change" or "3 changes". */
const countText = (count: number, noun: string) => `${count} ${noun}${count > 1 ? "s" : ""}`;

const branchName = (repository: Repository) => repository.branch ?? "detached";

/** An argument as a shell reads it, in quotes if it has characters a shell treats specially. */
function quoteForShell(arg: string): string {
  const isPlain = /^[\w./:=@+-]+$/.test(arg);
  if (isPlain) return arg;
  // A quote can't go inside single quotes, so close them, add an escaped quote, and open them again
  const escaped = arg.replace(/'/g, "'\\''");
  return `'${escaped}'`;
}

/** The commit a repository was at, like "main @ 1a2b3c4 + 2 uncommitted", or null without one. */
function commitSummary(repository: Repository | undefined): string | null {
  if (!repository?.commit) return null;
  const commit = `${branchName(repository)} @ ${repository.commit.slice(0, SHORT_COMMIT_LENGTH)}`;
  const uncommitted = repository.changed.length;
  return uncommitted ? `${commit} + ${uncommitted} uncommitted` : commit;
}

/** What the closed panel says: the seed, the commit and whether the spec has changed since. */
function summaryText(data: TrainedWithData, changes: SpecChange[] | null): string {
  const parts: string[] = [];
  if (data.seed != null) parts.push(`seed ${data.seed}`);
  const commit = commitSummary(data.git[0]);
  if (commit) parts.push(commit);
  if (changes) {
    parts.push(changes.length ? `${countText(changes.length, "spec change")} since` : "the spec as it is now");
  }
  return parts.join(" · ");
}

/** How the spec the run trained compares with the saved one. `changes` is null if it can't be compared. */
function specComparison(changes: SpecChange[] | null): string {
  if (changes === null) return "Copied into the run";
  if (!changes.length) return "The same as the spec as it's saved now";
  return `${countText(changes.length, "change")} since, in the spec as it's saved now:`;
}

type CopyTarget = "directory" | "command";

/** A panel that opens to show what a run trained with. */
export function TrainedWith({ run }: { run: Run }) {
  const [data, setData] = useState<TrainedWithData | null>(null);
  const [savedSpec, setSavedSpec] = useState<SpecData | null>(null);
  const [viewingSpec, setViewingSpec] = useState(false);
  // The last text copied, and whether the browser allowed it
  const [copied, setCopied] = useState<{ target: CopyTarget; worked: boolean } | null>(null);

  // Load again when the run's status changes, since training writes checkpoints. The last reply
  // stays on the page while this loads, so an open panel stays open.
  useEffect(() => {
    let current = true;
    api.trainedWith(run.id).then(
      (reply) => {
        if (current) setData(reply);
      },
      () => undefined,
    );
    if (run.experiment_kind === "spec") {
      api.spec(run.experiment_id).then(
        (reply) => {
          if (current) setSavedSpec(reply.spec);
        },
        () => {
          if (current) setSavedSpec(null);
        },
      );
    }
    return () => {
      current = false;
    };
  }, [run.id, run.experiment_id, run.experiment_kind, run.status]);

  if (!data) return null;
  const changes = data.spec && savedSpec ? specChanges(data.spec, savedSpec) : null;
  const command = run.command.map(quoteForShell).join(" ");

  const copy = async (target: CopyTarget, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied({ target, worked: true });
    } catch {
      setCopied({ target, worked: false });
    }
    setTimeout(() => setCopied(null), COPIED_MESSAGE_MS);
  };
  const copyLabel = (target: CopyTarget) => {
    if (copied?.target !== target) return "Copy";
    return copied.worked ? "Copied" : "Couldn't copy";
  };

  return (
    <details className="trained-with">
      <summary>
        <span className="trained-with-title">Trained with</span>
        <span className="muted">{summaryText(data, changes)}</span>
      </summary>

      <dl className="trained-with-list">
        {data.spec && (
          <>
            <dt>Spec</dt>
            <dd>
              <div className="trained-with-row">
                <span>{specComparison(changes)}</span>
                <button className="button secondary small" onClick={() => setViewingSpec(true)}>
                  View as trained
                </button>
              </div>
              {changes && changes.length > 0 && (
                <ul className="spec-changes">
                  {changes.slice(0, MAX_CHANGES_LISTED).map((change) => (
                    <li key={change.path}>
                      <span className="mono">{change.path}</span>{" "}
                      <span className="mono muted">{valueText(change.before)}</span> →{" "}
                      <span className="mono">{valueText(change.after)}</span>
                    </li>
                  ))}
                  {changes.length > MAX_CHANGES_LISTED && (
                    <li className="muted">and {changes.length - MAX_CHANGES_LISTED} more</li>
                  )}
                </ul>
              )}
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
              <span className="mono">{branchName(repository)}</span> at{" "}
              <span className="mono" title={repository.commit ?? undefined}>
                {repository.commit?.slice(0, SHORT_COMMIT_LENGTH) ?? "no commit"}
              </span>
              {repository.changed.length > 0 ? (
                <span className="warn" title={repository.changed.join("\n")}>
                  {" "}
                  with {countText(repository.changed.length, "uncommitted change")}, so the commit alone won't reproduce
                  it
                </span>
              ) : (
                <span className="muted">, nothing uncommitted</span>
              )}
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
          <div className="trained-with-row">
            <span className="mono path" title={data.log_dir}>
              <span dir="ltr">{data.log_dir}</span>
            </span>
            <button className="button secondary small" onClick={() => copy("directory", data.log_dir)}>
              {copyLabel("directory")}
            </button>
          </div>
        </dd>

        <dt>Command</dt>
        <dd>
          <div className="trained-with-row">
            <span className="mono path" title={command}>
              <span dir="ltr">{command}</span>
            </span>
            <button className="button secondary small" onClick={() => copy("command", command)}>
              {copyLabel("command")}
            </button>
          </div>
        </dd>
      </dl>

      {viewingSpec && data.spec && (
        <JsonView
          spec={data.spec}
          file={`spec.json, as run ${run.id} trained it`}
          selection={null}
          dirty={false}
          note="Read only. The spec this run copied into its log directory when it started."
          onClose={() => setViewingSpec(false)}
        />
      )}
    </details>
  );
}
