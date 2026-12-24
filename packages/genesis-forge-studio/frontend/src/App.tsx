import { FormEvent, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, errorMessage, Example, Experiment, isActive, Run, setShownWorkspace, WorkspaceInfo } from "./api";
import { ErrorBoundary } from "./ErrorBoundary";
import { NO_AUTOFILL } from "./inputs";
import { arrived, hashParams, navigate, setHash, stay } from "./nav";
import { RunView } from "./RunView";
import { TrustBanner } from "./TrustBanner";
import { WorkspacePicker } from "./Workspaces";

// three.js is most of the builder's weight, so it's loaded only once a spec is opened
const Builder = lazy(() => import("./Builder").then((m) => ({ default: m.Builder })));

// The arguments the studio passes a code experiment's train.py, as workspace.py checks for them
const CODE_TRAIN_ARGS = "--num_envs, --max_iterations, --device and --exp_name";

// How often the run list is refreshed, to catch runs started or finished elsewhere
const RUNS_REFRESH_MS = 5000;

type View = "build" | "runs";

/** The selection lives in the URL hash, so a reload or a shared link opens the same run. */
function readHash(): { experiment?: string; run?: string; view?: View } {
  const params = hashParams();
  return {
    experiment: params.get("experiment") ?? undefined,
    run: params.get("run") ?? undefined,
    view: params.get("view") === "runs" ? "runs" : undefined,
  };
}

function writeHash(experiment?: string, run?: string, view?: View) {
  const old = hashParams();
  const params = new URLSearchParams();
  if (experiment) params.set("experiment", experiment);
  // A spec opens in the builder, so only its runs are written
  if (experiment && view === "runs") {
    params.set("view", view);
    if (run) params.set("run", run);
  }
  // The builder writes `item` to the URL to record what's open. Keep it while the runs are
  // shown, so the builder reopens it. Drop it when the experiment changes, because the item
  // belongs to the old spec.
  const item = old.get("item");
  if (item && old.get("experiment") === experiment) params.set("item", item);
  setHash(params);
}

export function App() {
  // The workspace, which there's none of the first time, until one is picked
  const [workspaceInfo, setWorkspaceInfo] = useState<WorkspaceInfo | null>(null);
  const [switching, setSwitching] = useState(false);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [selectedId, setSelectedId] = useState<string | undefined>(readHash().experiment);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | undefined>(readHash().run);
  const [view, setView] = useState<View>(readHash().view ?? "build");
  const [error, setError] = useState<string | null>(null);
  // An element in the top bar where the builder draws its buttons
  const [toolbar, setToolbar] = useState<HTMLDivElement | null>(null);
  // The builder's unsaved edits, which leaving the experiment would lose
  const dirty = useRef(false);
  const onDirtyChange = useCallback((value: boolean) => {
    dirty.current = value;
  }, []);
  // The managers the builder's spec can't train without, for Train to warn of
  const [missing, setMissing] = useState<string[]>([]);

  const loadExperiments = useCallback(
    () =>
      api
        .experiments()
        .then((data) => {
          setExperiments(data.experiments);
          setExamples(data.examples);
          setLoaded(true);
          // Otherwise the first spec, or none, so a workspace of only code starts on a new spec
          const first = data.experiments.find((e) => e.kind === "spec");
          setSelectedId((current) => (current && data.experiments.some((e) => e.id === current) ? current : first?.id));
        })
        .catch((e) => setError(errorMessage(e))),
    [],
  );
  useEffect(() => {
    api
      .workspace()
      .then((info) => {
        setShownWorkspace(info.workspace);
        setWorkspaceInfo(info);
      })
      .catch((e) => setError(errorMessage(e)));
  }, []);
  const workspace = workspaceInfo?.workspace;
  // This follows workspaceInfo rather than its path, to load again when the same one is reopened
  useEffect(() => {
    if (workspaceInfo?.workspace) loadExperiments();
  }, [workspaceInfo, loadExperiments]);

  /** Show another workspace, which has none of this one's experiments or runs. */
  const openedWorkspace = (info: WorkspaceInfo) => {
    dirty.current = false;
    setSwitching(false);
    setLoaded(false);
    setExperiments([]);
    setRuns([]);
    setSelectedId(undefined);
    setSelectedRunId(undefined);
    setView("build");
    setError(null);
    navigate();
    setShownWorkspace(info.workspace);
    setWorkspaceInfo(info);
  };
  // Another tab or an AI assistant can switch the workspace too
  useEffect(() => {
    if (!workspace) return;
    const check = async () => {
      const info = await api.workspace().catch(() => null);
      if (!info) return;
      if (info.workspace === workspace) {
        // Code can be added to the workspace, or trusted in another tab
        setWorkspaceInfo((shown) => (shown?.needs_trust === info.needs_trust ? shown : info));
        return;
      }
      if (dirty.current) {
        setError(
          `The studio switched to ${info.workspace}, so your edits here can't be saved. Switch back to ${workspace} to save them.`,
        );
      } else openedWorkspace(info);
    };
    const timer = setInterval(check, RUNS_REFRESH_MS);
    return () => clearInterval(timer);
  }, [workspace]);
  const switchWorkspace = () => {
    if (dirty.current && !confirm("The spec has unsaved changes. Leave it anyway?")) return;
    setSwitching(true);
  };

  const experiment = experiments.find((e) => e.id === selectedId);
  const shownView: View = experiment?.kind === "spec" ? view : "runs";

  const select = (id: string, nextView?: View) => {
    if (id !== selectedId && dirty.current && !confirm("The spec has unsaved changes. Leave it anyway?")) return;
    dirty.current = false;
    navigate();
    setSelectedId(id);
    setSelectedRunId(undefined);
    if (nextView) setView(nextView);
  };

  // Back and Forward show what the URL they went to holds
  useEffect(() => {
    const onPop = () => {
      const { experiment: id, run, view: nextView } = readHash();
      if (id !== selectedId && dirty.current && !confirm("The spec has unsaved changes. Leave it anyway?")) {
        stay();
        return;
      }
      if (id !== selectedId) dirty.current = false;
      arrived();
      setSelectedId(id);
      setSelectedRunId(run);
      setView(nextView ?? "build");
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [selectedId]);

  useEffect(() => {
    setRuns([]);
    if (!selectedId || !workspace) return;
    // A reply that comes after another experiment is picked must be ignored, or it would
    // replace that experiment's runs
    let current = true;
    const loadRuns = async () => {
      try {
        const loadedRuns = await api.runs(selectedId);
        if (current) setRuns(loadedRuns);
      } catch (e) {
        if (current) setError(errorMessage(e));
      }
    };
    loadRuns();
    const timer = setInterval(loadRuns, RUNS_REFRESH_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [selectedId, workspace]);

  // Show the newest run unless one was picked, and keep the URL in step. The list can still
  // hold the last experiment's runs for a moment after another is picked.
  const experimentRuns = runs.filter((r) => r.experiment_id === selectedId);
  const selectedRun = experimentRuns.find((r) => r.id === selectedRunId) ?? experimentRuns[0];
  useEffect(() => writeHash(selectedId, selectedRun?.id, shownView), [selectedId, selectedRun?.id, shownView]);

  const updateRun = useCallback((run: Run) => {
    setRuns((current) => current.map((r) => (r.id === run.id ? run : r)));
  }, []);

  const grouped = useMemo(() => {
    return (["spec", "code"] as const).map((kind) => ({
      kind,
      items: experiments.filter((e) => e.kind === kind),
    }));
  }, [experiments]);

  const created = async (spec: Experiment) => {
    await loadExperiments();
    select(spec.id, "build");
  };

  if (!workspaceInfo) {
    return error ? <div className="banner error">{error}</div> : null;
  }
  if (!workspace) return <WorkspacePicker info={workspaceInfo} onOpened={openedWorkspace} />;

  return (
    <div className="layout">
      {switching && (
        <WorkspacePicker info={workspaceInfo} onOpened={openedWorkspace} onCancel={() => setSwitching(false)} />
      )}
      <header className="topbar">
        <span className="brand-mark" title="Genesis Forge Studio" aria-hidden />
        <ExperimentPicker
          workspace={workspace}
          groups={grouped}
          examples={examples}
          selected={experiment}
          searching={!loaded && !error}
          onSelect={(id) => select(id)}
          onCreated={created}
          onSwitchWorkspace={switchWorkspace}
        />
        {experiment?.kind === "spec" && (
          <div className="view-tabs" role="tablist" aria-label="View">
            {(["build", "runs"] as const).map((v) => (
              <button
                key={v}
                role="tab"
                aria-selected={shownView === v}
                className={`view-tab${shownView === v ? " selected" : ""}`}
                onClick={() => {
                  navigate();
                  setView(v);
                }}
              >
                {v === "build" ? "Build" : `Runs${experimentRuns.length ? ` (${experimentRuns.length})` : ""}`}
              </button>
            ))}
          </div>
        )}
        <div className="topbar-tools" ref={setToolbar} />
        {experiment && (
          <LaunchForm
            experiment={experiment}
            missing={experiment.kind === "spec" ? missing : []}
            onStarted={(run) => {
              setRuns((current) => [run, ...current]);
              navigate();
              setSelectedRunId(run.id);
              setView("runs");
            }}
            onError={setError}
          />
        )}
      </header>

      <main className={`main${shownView === "build" ? " wide" : ""}`}>
        {workspaceInfo.needs_trust && <TrustBanner workspace={workspace} onTrusted={setWorkspaceInfo} />}
        {error && (
          <div className="banner error" role="alert">
            {error}
            <button className="link" onClick={() => setError(null)}>
              Dismiss
            </button>
          </div>
        )}
        {experiment ? (
          <>
            {/* Kept while the runs are shown, so its edits and 3D view stay as they were */}
            {experiment.kind === "spec" && (
              <div className="builder-host" hidden={shownView !== "build"}>
                <ErrorBoundary key={experiment.id}>
                  <Suspense fallback={<p className="muted">Loading the builder…</p>}>
                    <Builder
                      key={experiment.id}
                      experiment={experiment}
                      codeAllowed={!workspaceInfo.needs_trust}
                      onDirtyChange={onDirtyChange}
                      onMissingChange={setMissing}
                      onSaved={loadExperiments}
                      toolbar={shownView === "build" ? toolbar : null}
                      onOpen={async (id) => {
                        await loadExperiments();
                        select(id);
                      }}
                    />
                  </Suspense>
                </ErrorBoundary>
              </div>
            )}
            {shownView === "runs" && (
              <>
                {experimentRuns.length > 0 && (
                  <RunTabs runs={experimentRuns} selectedId={selectedRun?.id} onSelect={setSelectedRunId} />
                )}
                {selectedRun ? (
                  <RunView key={selectedRun.id} initial={selectedRun} onChange={updateRun} />
                ) : (
                  <div className="empty">
                    <h2>No runs yet</h2>
                    {experiment.unsupported ? (
                      <p className="muted">
                        The studio can't train it: {experiment.unsupported}.
                        {experiment.kind === "code" && ` It passes train.py ${CODE_TRAIN_ARGS}.`}
                      </p>
                    ) : (
                      <p className="muted">
                        Start one with Train, above. Its progress, charts and videos will show here.
                      </p>
                    )}
                  </div>
                )}
              </>
            )}
          </>
        ) : loaded && !experiments.some((e) => e.kind === "spec") ? (
          <div className="empty welcome">
            <h2>Start your first spec</h2>
            <p className="muted">
              A spec describes a robot's environment: its scene, what it controls and senses, and what it's rewarded
              for.
            </p>
            <div className="welcome-form">
              <NewSpecForm specs={[]} examples={examples} onCreated={created} />
            </div>
          </div>
        ) : (
          loaded && <div className="empty">Pick an experiment.</div>
        )}
      </main>
    </div>
  );
}

/** The experiment shown, and a menu of the others: the workspace's specs, then its code experiments. */
function ExperimentPicker({
  workspace,
  groups,
  examples,
  selected,
  searching,
  onSelect,
  onCreated,
  onSwitchWorkspace,
}: {
  workspace: string;
  groups: { kind: "spec" | "code"; items: Experiment[] }[];
  examples: Example[];
  selected?: Experiment;
  searching: boolean;
  onSelect: (id: string) => void;
  onCreated: (experiment: Experiment) => void;
  onSwitchWorkspace: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) {
      setCreating(false);
      return;
    }
    const onClick = (e: MouseEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // So the builder doesn't also close its inspector
      e.preventDefault();
      setOpen(false);
    };
    document.addEventListener("mousedown", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="picker" ref={root}>
      <button className="picker-button" onClick={() => setOpen(!open)} aria-expanded={open} title={selected?.path}>
        {selected && <span className={`kind kind-${selected.kind}`}>{selected.kind}</span>}
        <span className="picker-name">
          {selected?.name ?? (searching ? "Looking for experiments…" : "Pick an experiment")}
        </span>
        <span className="picker-caret" aria-hidden>
          ▾
        </span>
      </button>
      {open && (
        <div className="picker-menu">
          <div className="picker-workspace">
            <span className="nav-heading">
              Workspace
              <button
                className="link"
                onClick={() => {
                  setOpen(false);
                  onSwitchWorkspace();
                }}
              >
                Switch…
              </button>
            </span>
            {workspace}
          </div>
          <nav>
            {groups.map(
              ({ kind, items }) =>
                items.length > 0 && (
                  <div key={kind} className="nav-group">
                    <div className="nav-heading">{kind === "spec" ? "Spec experiments" : "Code experiments"}</div>
                    {items.map((e) => (
                      <button
                        key={e.id}
                        className={`nav-item${e.id === selected?.id ? " selected" : ""}${e.unsupported ? " disabled" : ""}`}
                        title={e.unsupported ?? e.path}
                        onClick={() => {
                          setOpen(false);
                          onSelect(e.id);
                        }}
                      >
                        <span className="nav-name">{e.name}</span>
                        <span className="nav-path">{e.id.slice(e.id.indexOf(":") + 1)}</span>
                      </button>
                    ))}
                  </div>
                ),
            )}
          </nav>
          <div className="picker-foot">
            {creating ? (
              <NewSpecForm
                specs={groups.find((g) => g.kind === "spec")?.items ?? []}
                examples={examples}
                onCancel={() => setCreating(false)}
                onCreated={(created) => {
                  setOpen(false);
                  onCreated(created);
                }}
              />
            ) : (
              <button className="button secondary new-spec" onClick={() => setCreating(true)}>
                + New spec
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

/**
 * Train, the page's one main button. It opens how many environments and iterations to run,
 * on which device: settings changed now and then, so they're kept out of the bar.
 */
function LaunchForm({
  experiment,
  missing,
  onStarted,
  onError,
}: {
  experiment: Experiment;
  missing: string[];
  onStarted: (run: Run) => void;
  onError: (message: string) => void;
}) {
  const [numEnvs, setNumEnvs] = useState(experiment.defaults.num_envs ?? 4096);
  const [iterations, setIterations] = useState(experiment.defaults.max_iterations ?? 500);
  const [device, setDevice] = useState("gpu");
  const [starting, setStarting] = useState(false);
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setNumEnvs(experiment.defaults.num_envs ?? 4096);
    setIterations(experiment.defaults.max_iterations ?? 500);
  }, [experiment.id, experiment.defaults.num_envs, experiment.defaults.max_iterations]);

  useEffect(() => {
    if (!open) return;
    const onClick = (e: MouseEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // So the builder doesn't also close its inspector
      e.preventDefault();
      setOpen(false);
    };
    document.addEventListener("mousedown", onClick);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onClick);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const start = async (e: FormEvent) => {
    e.preventDefault();
    setStarting(true);
    try {
      onStarted(
        await api.startRun({ experiment_id: experiment.id, num_envs: numEnvs, max_iterations: iterations, device }),
      );
      setOpen(false);
    } catch (err) {
      onError(errorMessage(err));
    } finally {
      setStarting(false);
    }
  };

  if (experiment.unsupported) {
    return <span className="launch-warning">The studio can't run this experiment: {experiment.unsupported}.</span>;
  }
  return (
    <div className="launch" ref={root}>
      <button className="button primary" onClick={() => setOpen(!open)} aria-expanded={open}>
        Train <span aria-hidden>▾</span>
      </button>
      {open && (
        <form className="popover launch-form" onSubmit={start}>
          <label>
            Environments
            <input
              className="input"
              type="number"
              min={1}
              value={numEnvs}
              onChange={(e) => setNumEnvs(Number(e.target.value))}
              required
              autoFocus
            />
          </label>
          <label>
            Iterations
            <input
              className="input"
              type="number"
              min={1}
              value={iterations}
              onChange={(e) => setIterations(Number(e.target.value))}
              required
            />
          </label>
          <label>
            Device
            <select className="input" value={device} onChange={(e) => setDevice(e.target.value)}>
              <option value="gpu">GPU</option>
              <option value="cpu">CPU</option>
            </select>
          </label>
          {missing.length > 0 && (
            <div className="launch-missing" role="alert">
              Add these managers first, or the run will fail or learn nothing:
              <ul>
                {missing.map((what) => (
                  <li key={what}>{what}</li>
                ))}
              </ul>
            </div>
          )}
          <button className="button primary" type="submit" disabled={starting}>
            {starting ? "Starting…" : "Start run"}
          </button>
        </form>
      )}
    </div>
  );
}

function NewSpecForm({
  specs,
  examples,
  onCreated,
  onCancel,
}: {
  specs: Experiment[];
  examples: Example[];
  onCreated: (experiment: Experiment) => void;
  /** Left out where there's nothing to go back to */
  onCancel?: () => void;
}) {
  const [name, setName] = useState("");
  const [startFrom, setStartFrom] = useState("blank");
  const [error, setError] = useState<string | null>(null);

  const create = async (e: FormEvent) => {
    e.preventDefault();
    try {
      onCreated(await api.newSpec(name.trim(), startFrom));
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  return (
    <form className="new-spec-form" onSubmit={create}>
      <label>
        Name
        <input
          className="input"
          value={name}
          onChange={(e) => setName(e.target.value)}
          autoFocus
          required
          placeholder="go2-walk"
          {...NO_AUTOFILL}
        />
      </label>
      <label>
        Start from
        <select className="input" value={startFrom} onChange={(e) => setStartFrom(e.target.value)}>
          <option value="blank">Blank template</option>
          {examples.length > 0 && (
            <optgroup label="Examples">
              {examples.map((example) => (
                <option key={example.id} value={example.id}>
                  {example.name}
                </option>
              ))}
            </optgroup>
          )}
          {specs.length > 0 && (
            <optgroup label="In this workspace">
              {specs.map((s) => (
                <option key={s.id} value={s.id}>
                  A copy of {s.name}
                </option>
              ))}
            </optgroup>
          )}
        </select>
      </label>
      {error && <p className="bad small">{error}</p>}
      <div className="row-actions">
        <button className="button primary" type="submit" disabled={!name.trim()}>
          Create
        </button>
        {onCancel && (
          <button className="button secondary" type="button" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
      <p className="muted small">Saved in the workspace's specs/ folder.</p>
    </form>
  );
}

function RunTabs({ runs, selectedId, onSelect }: { runs: Run[]; selectedId?: string; onSelect: (id: string) => void }) {
  return (
    <div className="run-tabs" role="tablist" aria-label="Runs">
      {runs.map((run) => (
        <button
          key={run.id}
          role="tab"
          aria-selected={run.id === selectedId}
          className={`run-tab${run.id === selectedId ? " selected" : ""}`}
          onClick={() => onSelect(run.id)}
        >
          <span className={`dot status-${run.status}${isActive(run) ? " pulse" : ""}`} aria-hidden />
          <span>
            {new Date(run.created_at * 1000).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" })}
          </span>
          <span className="muted">
            {run.iteration}/{run.total_iterations ?? run.max_iterations}
          </span>
        </button>
      ))}
    </div>
  );
}
