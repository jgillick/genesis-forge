// What a run trained with: the spec it copied into its log directory and how today's differs,
// its seed, the code it ran (commit and uncommitted changes), checkpoints and where it all is
import { Fragment, useEffect, useState } from "react";
import { api, Run, SpecData, TrainedWith as TrainedWithData } from "./api";
import { JsonView } from "./JsonView";
import { isPlainObject } from "./spec";

// More changes than this are counted rather than listed
const CHANGES_LISTED = 12;

interface Change {
  path: string;
  before: unknown;
  after: unknown;
}

/**
 * The values that differ between two specs, by where they are. Managers are told apart by id
 * rather than by place in the list, so adding one doesn't make every later one a change.
 */
function changes(before: SpecData, after: SpecData): Change[] {
  const keyed = (spec: SpecData) => ({
    ...spec,
    managers: Object.fromEntries(spec.managers.map((m) => [m.id, m])),
  });
  const found: Change[] = [];
  const walk = (a: unknown, b: unknown, path: string) => {
    if (isPlainObject(a) && isPlainObject(b)) {
      for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
        walk(a[key], b[key], path ? `${path}.${key}` : key);
      }
    } else if (JSON.stringify(a) !== JSON.stringify(b)) {
      found.push({ path, before: a, after: b });
    }
  };
  walk(keyed(before), keyed(after), "");
  return found;
}

const shown = (value: unknown) => (value === undefined ? "—" : JSON.stringify(value));

export function TrainedWith({ run }: { run: Run }) {
  const [data, setData] = useState<TrainedWithData | null>(null);
  const [current, setCurrent] = useState<SpecData | null>(null);
  const [viewing, setViewing] = useState(false);
  const [copied, setCopied] = useState<string | null>(null);

  // Read again as the run's status changes, since checkpoints are written as it trains. The last
  // reply is shown while this loads, so an open panel stays open.
  useEffect(() => {
    let latest = true;
    api.trainedWith(run.id).then(
      (reply) => latest && setData(reply),
      () => undefined,
    );
    if (run.experiment_kind === "spec") {
      // A spec run is compared with the spec as it's saved now
      api.spec(run.experiment_id).then(
        (reply) => latest && setCurrent(reply.spec),
        () => latest && setCurrent(null),
      );
    }
    return () => {
      latest = false;
    };
  }, [run.id, run.experiment_id, run.experiment_kind, run.status]);

  if (!data) return null;
  const diff = data.spec && current ? changes(data.spec, current) : null;
  const repo = data.git[0];
  const copy = async (what: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(what);
    } catch {
      setCopied(`${what}-failed`);
    }
    setTimeout(() => setCopied(null), 1500);
  };
  const copyLabel = (what: string, label: string) =>
    copied === what ? "Copied" : copied === `${what}-failed` ? "Couldn't copy" : label;
  // The command, quoted where a shell needs it
  const command = run.command
    .map((arg) => (/^[\w./:=@+-]+$/.test(arg) ? arg : `'${arg.replace(/'/g, "'\\''")}'`))
    .join(" ");

  return (
    <details className="trained-with">
      <summary>
        <span className="trained-with-title">Trained with</span>
        <span className="muted">
          {[
            data.seed != null && `seed ${data.seed}`,
            repo?.commit &&
              `${repo.branch ?? "detached"} @ ${repo.commit.slice(0, 7)}${repo.changed.length ? ` + ${repo.changed.length} uncommitted` : ""}`,
            diff &&
              (diff.length ? `${diff.length} spec change${diff.length > 1 ? "s" : ""} since` : "the spec as it is now"),
          ]
            .filter(Boolean)
            .join(" · ")}
        </span>
      </summary>

      <dl className="trained-with-list">
        {data.spec && (
          <>
            <dt>Spec</dt>
            <dd>
              <div className="trained-with-row">
                <span>
                  {diff === null
                    ? "Copied into the run"
                    : diff.length
                      ? `${diff.length} change${diff.length > 1 ? "s" : ""} since, in the spec as it's saved now:`
                      : "The same as the spec as it's saved now"}
                </span>
                <button className="button secondary small" onClick={() => setViewing(true)}>
                  View as trained
                </button>
              </div>
              {diff && diff.length > 0 && (
                <ul className="spec-changes">
                  {diff.slice(0, CHANGES_LISTED).map((c) => (
                    <li key={c.path}>
                      <span className="mono">{c.path}</span> <span className="mono muted">{shown(c.before)}</span> →{" "}
                      <span className="mono">{shown(c.after)}</span>
                    </li>
                  ))}
                  {diff.length > CHANGES_LISTED && <li className="muted">and {diff.length - CHANGES_LISTED} more</li>}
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

        {data.git.map((r) => (
          <Fragment key={r.name}>
            <dt>{data.git.length > 1 ? `Code (${r.name})` : "Code"}</dt>
            <dd>
              <span className="mono">{r.branch ?? "detached"}</span> at{" "}
              <span className="mono" title={r.commit ?? undefined}>
                {r.commit?.slice(0, 7) ?? "no commit"}
              </span>
              {r.changed.length > 0 ? (
                <span className="warn" title={r.changed.join("\n")}>
                  {" "}
                  with {r.changed.length} uncommitted change{r.changed.length > 1 ? "s" : ""}, so the commit alone won't
                  reproduce it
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
            <dd className="mono">{data.checkpoints.map((c) => c.file).join(", ")}</dd>
          </>
        )}

        <dt>Log directory</dt>
        <dd>
          <div className="trained-with-row">
            <span className="mono path" title={data.log_dir}>
              <span dir="ltr">{data.log_dir}</span>
            </span>
            <button className="button secondary small" onClick={() => copy("dir", data.log_dir)}>
              {copyLabel("dir", "Copy")}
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
              {copyLabel("command", "Copy")}
            </button>
          </div>
        </dd>
      </dl>

      {viewing && data.spec && (
        <JsonView
          spec={data.spec}
          file={`spec.json, as run ${run.id} trained it`}
          selection={null}
          dirty={false}
          note="Read only. The spec this run copied into its log directory when it started."
          onClose={() => setViewing(false)}
        />
      )}
    </details>
  );
}
