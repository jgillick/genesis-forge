// The page of one training run
import { UIEvent, useEffect, useRef, useState } from "react";
import { api, errorMessage, fromEpochSeconds, isActive, Run, Scalars, TagGroup, Video } from "../shared/api";
import { Chart } from "./Chart";
import { Stage, StageList } from "./Stages";
import { TrainedWith } from "./TrainedWith";

// How many lines of output the log panel keeps
const MAX_LOG_LINES = 1000;
// Follow new output while the log is scrolled to within this distance of its end
const LOG_FOLLOW_SLACK_PX = 24;
const SMALL_CHART_HEIGHT_PX = 140;

// Short names for the two charts shown by default
const TRAINING_TITLES: Record<string, string> = {
  "Train/mean_reward": "Mean reward",
  "Train/mean_episode_length": "Mean episode length",
};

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

/** Lines of a run's output. `count` is how many the run has printed, up to the last line here. */
interface LogMessage {
  lines: string[];
  count: number;
}

interface RunViewProps {
  /** The run as it is when the view opens. The event stream updates it from there. */
  initial: Run;
  onChange: (run: Run) => void;
}

/** One run: its progress, charts, latest video and output. They update while it trains. */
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
    // How many lines of the log are on the page. The server sends the log again after a
    // reconnect, so this is used to skip lines already shown.
    let seen = 0;
    const events = new EventSource(api.eventsUrl(initial.id));
    events.addEventListener("run", (event) => {
      const next = JSON.parse(event.data) as Run;
      setRun(next);
      onChange(next);
    });
    events.addEventListener("log", (event) => {
      const { lines: sent, count } = JSON.parse(event.data) as LogMessage;
      const countBeforeSent = count - sent.length;
      const alreadyShown = Math.max(0, seen - countBeforeSent);
      const added = sent.slice(alreadyShown);
      seen = Math.max(seen, count);
      setLines((current) => [...current, ...added].slice(-MAX_LOG_LINES));
    });
    events.addEventListener("video", (event) => setVideo(JSON.parse(event.data) as Video));
    return () => events.close();
  }, [initial.id, onChange]);

  // Load the scalars again whenever an iteration finishes, and once more when the run ends
  useEffect(() => {
    let cancelled = false;
    const loadScalars = async () => {
      try {
        const tags = await api.tags(run.id);
        if (cancelled) return;
        setTrainingTags(tags.training);
        setGroups(tags.groups);
        // Without a list of tags, the server sends every scalar
        const wantedTags = showAll ? undefined : tags.training;
        const values = await api.scalars(run.id, wantedTags);
        if (cancelled) return;
        // Keep the other metrics' scalars, so they show at once if the user turns them on again
        setScalars((current) => (showAll ? values : { ...current, ...values }));
      } catch {
        // The run may not have written any events yet
      }
    };
    loadScalars();
    return () => {
      cancelled = true;
    };
  }, [run.id, run.iteration, run.status, showAll]);

  const stop = async () => {
    setStopping(true);
    setStopError(null);
    try {
      const stopped = await api.stopRun(run.id);
      onChange(stopped);
    } catch (error) {
      setStopError(errorMessage(error));
    } finally {
      setStopping(false);
    }
  };

  const total = run.total_iterations ?? run.max_iterations;
  const fraction = total ? Math.min(run.iteration / total, 1) : 0;
  const metricCount = groups.reduce((count, group) => count + group.tags.length, 0);
  const stopLabel = run.status === "queued" ? "Cancel" : "Stop";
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
              {stopping ? "Stopping…" : stopLabel}
            </button>
          )}
        </div>
      </header>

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
        </span>
        <span className="muted">{progressNote(run)}</span>
      </div>
      {stage && <StageList stages={runStages(run)} current={stage} since={run.stage_at} />}
      <TrainedWith run={run} />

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

      <div className="run-bottom">
        <VideoPanel runId={run.id} latest={video} />
        <LogPanel lines={lines} />
      </div>
    </section>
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

function StatusPill({ run }: { run: Run }) {
  return <span className={`pill status-${run.status}`}>{run.status}</span>;
}

/** What the run is doing or how it ended, in a few words. */
function progressNote(run: Run): string {
  switch (run.status) {
    case "queued":
      return "Waiting for the run before it to finish";
    case "running":
      if (run.eta) return `ETA ${run.eta}`;
      // During a stage, the list of stages says what the run is doing
      return run.stage ? "" : "Starting…";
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

/** How long a finished run took, like "1h 5m" or "40s". */
function duration(run: Run): string {
  if (!run.started_at || !run.ended_at) return "—";
  const seconds = Math.round(run.ended_at - run.started_at);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secondsLeft = seconds % 60;
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${secondsLeft}s`;
  return `${secondsLeft}s`;
}

/** A tag without its group, like "height_target" for "Rewards / height_target". */
function shortTag(tag: string, group: string): string {
  // The server puts tags that have no group of their own in "Other"
  if (group === "Other") return tag;
  const name = tag.slice(tag.indexOf("/") + 1).trim();
  return name || tag;
}

/**
 * A video's name and when it was saved. The name is an iteration, step or episode, depending on
 * how the run triggers its videos.
 */
const videoLabel = (video: Video) => `${video.name} · ${fromEpochSeconds(video.mtime).toLocaleTimeString()}`;

/** Plays the newest video, or an earlier one picked from the list. */
function VideoPanel({ runId, latest }: { runId: string; latest: Video | null }) {
  const [videos, setVideos] = useState<Video[]>([]);
  // The name of the video the user picked. Null shows the newest one, and changes as new ones arrive.
  const [picked, setPicked] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    api.videos(runId).then(
      (list) => {
        if (current) setVideos(list);
      },
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [runId, latest?.name]);

  const video = videos.find(({ name }) => name === picked) ?? videos[0] ?? latest;

  return (
    <div className="panel video-panel">
      <div className="panel-title">
        <h3>{picked ? "Video" : "Latest video"}</h3>
        {videos.length > 1 ? (
          <select
            className="input video-picker"
            aria-label="Video"
            value={picked ?? ""}
            onChange={(event) => setPicked(event.target.value || null)}
          >
            <option value="">Latest · {videoLabel(videos[0])}</option>
            {videos.slice(1).map((earlier) => (
              <option key={earlier.name} value={earlier.name}>
                {videoLabel(earlier)}
              </option>
            ))}
          </select>
        ) : (
          video && <span className="muted">{videoLabel(video)}</span>
        )}
      </div>
      {video ? (
        // The key makes a new player for each video. Otherwise it would keep playing the old one.
        <video key={video.name} src={api.videoUrl(runId, video.name)} controls autoPlay muted loop playsInline />
      ) : (
        <div className="video-empty">No video yet. One is saved as training reaches each recording.</div>
      )}
    </div>
  );
}

/** The run's output, closed until the user opens it. */
function LogPanel({ lines }: { lines: string[] }) {
  const [open, setOpen] = useState(false);
  const pre = useRef<HTMLPreElement>(null);
  // Whether the log is scrolled to its end, so it should follow new output
  const following = useRef(true);

  // Keep the newest output in view, unless the user has scrolled up
  useEffect(() => {
    const element = pre.current;
    if (element && following.current) element.scrollTop = element.scrollHeight;
  }, [lines, open]);

  const onScroll = (event: UIEvent<HTMLPreElement>) => {
    const { scrollHeight, scrollTop, clientHeight } = event.currentTarget;
    const distanceFromEnd = scrollHeight - scrollTop - clientHeight;
    following.current = distanceFromEnd < LOG_FOLLOW_SLACK_PX;
  };

  return (
    <div className="panel log-panel">
      <button className="panel-title as-button" onClick={() => setOpen(!open)} aria-expanded={open}>
        <h3>Output</h3>
        <span className="muted">{open ? "Hide" : `Show (${lines.length} lines)`}</span>
      </button>
      {open && (
        <pre ref={pre} onScroll={onScroll}>
          {lines.join("\n") || "No output yet."}
        </pre>
      )}
    </div>
  );
}
