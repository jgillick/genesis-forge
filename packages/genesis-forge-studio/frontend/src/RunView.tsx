import { useEffect, useRef, useState } from "react";
import { api, errorMessage, isActive, Run, Scalars, TagGroup, Video } from "./api";
import { Chart } from "./Chart";
import { Stage, StageList } from "./Stages";
import { TrainedWith } from "./TrainedWith";

// How many lines of output the log panel keeps
const LOG_LINES = 1000;

// Short names for the two charts shown by default
const TRAINING_TITLES: Record<string, string> = {
  "Train/mean_reward": "Mean reward",
  "Train/mean_episode_length": "Mean episode length",
};

/** What a run does before its first iteration, which can take minutes. */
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

interface RunViewProps {
  initial: Run;
  onChange: (run: Run) => void;
}

/** One run: its progress, charts, latest video and output, kept live while it trains. */
export function RunView({ initial, onChange }: RunViewProps) {
  const [run, setRun] = useState(initial);
  const [lines, setLines] = useState<string[]>([]);
  const [video, setVideo] = useState<Video | null>(null);
  const [showAll, setShowAll] = useState(false);
  const [trainingTags, setTrainingTags] = useState<string[]>(Object.keys(TRAINING_TITLES));
  const [groups, setGroups] = useState<TagGroup[]>([]);
  const [scalars, setScalars] = useState<Scalars>({});
  const [stopping, setStopping] = useState(false);
  const [stopError, setStopError] = useState<string | null>(null);

  // The event stream sends the run, its output and new videos as they happen
  useEffect(() => {
    // The server sends the log again after a reconnect. Use the line count to skip lines already
    // shown.
    let seen = 0;
    const events = new EventSource(api.eventsUrl(initial.id));
    events.addEventListener("run", (e) => {
      const next = JSON.parse((e as MessageEvent).data) as Run;
      setRun(next);
      onChange(next);
    });
    events.addEventListener("log", (e) => {
      const { lines: sent, count } = JSON.parse((e as MessageEvent).data) as { lines: string[]; count: number };
      // The lines sent are the last ones up to line number `count`
      const added = sent.slice(Math.max(0, seen - (count - sent.length)));
      seen = Math.max(seen, count);
      setLines((current) => [...current, ...added].slice(-LOG_LINES));
    });
    events.addEventListener("video", (e) => setVideo(JSON.parse((e as MessageEvent).data) as Video));
    return () => events.close();
    // onChange is the parent's setter; following it would reconnect on every render
  }, [initial.id]);

  // Scalars are read again whenever an iteration finishes, and once more when the run ends
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const tags = await api.tags(run.id);
        if (cancelled) return;
        setTrainingTags(tags.training);
        setGroups(tags.groups);
        const wanted = showAll ? undefined : tags.training;
        const values = await api.scalars(run.id, wanted);
        if (!cancelled) setScalars((current) => (showAll ? values : { ...current, ...values }));
      } catch {
        // The run may not have written any events yet
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [run.id, run.iteration, run.status, showAll]);

  const stop = async () => {
    setStopping(true);
    setStopError(null);
    try {
      onChange(await api.stopRun(run.id));
    } catch (error) {
      setStopError(errorMessage(error));
    } finally {
      setStopping(false);
    }
  };

  const total = run.total_iterations ?? run.max_iterations;
  const fraction = total ? Math.min(run.iteration / total, 1) : 0;
  const metricCount = groups.reduce((n, g) => n + g.tags.length, 0);
  const stage = run.status === "running" ? run.stage : null;

  return (
    <section className="run">
      <header className="run-header">
        <div className="run-heading">
          <StatusPill run={run} />
          <h2>Run {run.id}</h2>
          <span className="muted">
            {run.num_envs.toLocaleString()} envs · {run.device.toUpperCase()}
          </span>
        </div>
        <div className="run-actions">
          {stopError && (
            <span className="bad" role="alert">
              Couldn't stop it: {stopError}
            </span>
          )}
          <a className="button secondary" href="/tensorboard/" target="_blank" rel="noreferrer">
            Open TensorBoard ↗
          </a>
          {isActive(run) && (
            <button className="button danger" onClick={stop} disabled={stopping}>
              {stopping ? "Stopping…" : run.status === "queued" ? "Cancel" : "Stop"}
            </button>
          )}
        </div>
      </header>

      <div className={`progress${stage ? " waiting" : ""}`} role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={run.iteration}>
        <div className={`progress-fill status-${run.status}`} style={{ width: `${fraction * 100}%` }} />
      </div>
      <div className="progress-text">
        <span>
          Iteration <strong>{run.iteration.toLocaleString()}</strong> of {total.toLocaleString()}
        </span>
        <span className="muted">{progressNote(run)}</span>
      </div>
      {stage && <StageList stages={runStages(run)} current={stage} since={run.stage_at} />}
      <TrainedWith run={run} />

      <div className="section-bar">
        <h3>{showAll ? "All metrics" : "Training"}</h3>
        <label className="toggle">
          <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
          Show all metrics{metricCount ? ` (${metricCount})` : ""}
        </label>
      </div>

      {showAll ? (
        groups.length ? (
          groups.map((group) => (
            <div key={group.name} className="metric-group">
              <h4>{group.name}</h4>
              <div className="chart-grid small">
                {group.tags.map((tag) => (
                  <Chart key={tag} title={shortTag(tag, group.name)} points={scalars[tag]} height={140} />
                ))}
              </div>
            </div>
          ))
        ) : (
          <p className="muted">No metrics yet. They appear after the first iteration.</p>
        )
      ) : (
        <div className="chart-grid">
          {trainingTags.map((tag) => (
            <Chart key={tag} title={TRAINING_TITLES[tag] ?? tag} points={scalars[tag]} />
          ))}
        </div>
      )}

      <div className="run-bottom">
        <VideoPanel runId={run.id} latest={video} />
        <LogPanel lines={lines} />
      </div>
    </section>
  );
}

function StatusPill({ run }: { run: Run }) {
  return <span className={`pill status-${run.status}`}>{run.status}</span>;
}

function progressNote(run: Run): string {
  switch (run.status) {
    case "queued":
      return "Waiting for the run before it to finish";
    case "running":
      // Before the first iteration, its stages are listed below instead
      return run.eta ? `ETA ${run.eta}` : run.stage ? "" : "Starting…";
    case "completed":
      return `Finished in ${duration(run)}`;
    case "failed":
      return `Failed with exit code ${run.exit_code} after ${duration(run)}. See the output below.`;
    case "stopped":
      return `Stopped after ${duration(run)}`;
    case "interrupted":
      return "The studio stopped while this run was going";
  }
}

function duration(run: Run): string {
  if (!run.started_at || !run.ended_at) return "—";
  const seconds = Math.round(run.ended_at - run.started_at);
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
}

/** "Rewards / height_target" in the Rewards group shows as "height_target". */
function shortTag(tag: string, group: string): string {
  const rest = tag.slice(tag.indexOf("/") + 1).trim();
  return group === "Other" ? tag : rest || tag;
}

/** The newest video as it's saved, or an earlier one picked from the list. */
function VideoPanel({ runId, latest }: { runId: string; latest: Video | null }) {
  const [videos, setVideos] = useState<Video[]>([]);
  // null follows the newest video; a name stays on that video while new ones arrive
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    api.videos(runId).then(
      (list) => current && setVideos(list),
      () => {},
    );
    return () => {
      current = false;
    };
  }, [runId, latest?.name]);

  const video = videos.find((v) => v.name === picked) ?? videos[0] ?? latest;
  // The name is an iteration, step or episode depending on how the run triggers videos, so it's shown as is
  const label = (v: Video) => `${v.name} · ${new Date(v.mtime * 1000).toLocaleTimeString()}`;

  return (
    <div className="panel video-panel">
      <div className="panel-title">
        <h3>{picked ? "Video" : "Latest video"}</h3>
        {videos.length > 1 ? (
          <select
            className="input video-picker"
            aria-label="Video"
            value={picked ?? ""}
            onChange={(e) => setPicked(e.target.value || null)}
          >
            <option value="">Latest · {label(videos[0])}</option>
            {videos.slice(1).map((v) => (
              <option key={v.name} value={v.name}>
                {label(v)}
              </option>
            ))}
          </select>
        ) : (
          video && <span className="muted">{label(video)}</span>
        )}
      </div>
      {video ? (
        // The key makes the player load each new video, rather than keep playing the old one
        <video key={video.name} src={api.videoUrl(runId, video.name)} controls autoPlay muted loop playsInline />
      ) : (
        <div className="video-empty">No video yet. One is saved as training reaches each recording.</div>
      )}
    </div>
  );
}

function LogPanel({ lines }: { lines: string[] }) {
  const [open, setOpen] = useState(false);
  const pre = useRef<HTMLPreElement>(null);
  const following = useRef(true);

  // Keep the newest output in view, unless the reader has scrolled up to look at something
  useEffect(() => {
    const element = pre.current;
    if (element && following.current) element.scrollTop = element.scrollHeight;
  }, [lines, open]);

  return (
    <div className="panel log-panel">
      <button className="panel-title as-button" onClick={() => setOpen(!open)} aria-expanded={open}>
        <h3>Output</h3>
        <span className="muted">{open ? "Hide" : `Show (${lines.length} lines)`}</span>
      </button>
      {open && (
        <pre
          ref={pre}
          onScroll={(e) => {
            const el = e.currentTarget;
            following.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
          }}
        >
          {lines.join("\n") || "No output yet."}
        </pre>
      )}
    </div>
  );
}
