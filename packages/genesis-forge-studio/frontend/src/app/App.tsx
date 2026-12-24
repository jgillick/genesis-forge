import { FormEvent, lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import {
  api,
  errorMessage,
  Example,
  Experiment,
  fromEpochSeconds,
  isActive,
  Run,
  setShownWorkspace,
  WorkspaceInfo,
} from "../shared/api";
import { ErrorBoundary } from "../shared/ErrorBoundary";
import { NO_AUTOFILL } from "../forms/inputs";
import { arrived, hashParams, navigate, setHash, stay } from "./nav";
import { RunView } from "../runs/RunView";
import { TrustBanner } from "./TrustBanner";
import { WorkspacePicker } from "./Workspaces";

// Load the builder only when a spec is opened, because it brings in three.js, which is large
const Builder = lazy(() => import("../builder/Builder").then((module) => ({ default: module.Builder })));

// The arguments the studio passes to a code experiment's train.py. Keep this the same as
// CODE_TRAIN_ARGS in workspace.py, which checks that train.py accepts them.
const CODE_TRAIN_ARGS = "--num_envs, --max_iterations, --device and --exp_name";

// What Train starts with when an experiment doesn't set its own, the same as TrainingSpec in
// genesis_forge/spec/schema.py
const DEFAULT_NUM_ENVS = 4096;
const DEFAULT_MAX_ITERATIONS = 500;

// How often to ask the server for the runs and the open workspace, which can change outside this page
const REFRESH_MS = 5000;

type View = "build" | "runs";
const VIEWS: View[] = ["build", "runs"];

/** What the URL hash says is open, so a reload or a shared link opens the same run. */
function readHash(): { experiment?: string; run?: string; view?: View } {
  const params = hashParams();
  return {
    experiment: params.get("experiment") ?? undefined,
    run: params.get("run") ?? undefined,
    view: params.get("view") === "runs" ? "runs" : undefined,
  };
}

function writeHash(experiment?: string, run?: string, view?: View) {
  const oldParams = hashParams();
  const params = new URLSearchParams();
  if (experiment) params.set("experiment", experiment);
  // The builder is the default view, so only the runs view is written
  if (experiment && view === "runs") {
    params.set("view", view);
    if (run) params.set("run", run);
  }
  // The builder writes `item` to the URL to record what's open. Keep it while the runs are
  // shown, so the builder reopens it. Drop it when the experiment changes, because the item
  // belongs to the old spec.
  const item = oldParams.get("item");
  const sameExperiment = oldParams.get("experiment") === experiment;
  if (item && sameExperiment) params.set("item", item);
  setHash(params);
}

/** The whole page: the top bar, and the open experiment's builder or runs. */
export function App() {
  // Null until the server replies. Its `workspace` is null until the user picks a folder.
  const [workspaceInfo, setWorkspaceInfo] = useState<WorkspaceInfo | null>(null);
  const [switching, setSwitching] = useState(false);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [examples, setExamples] = useState<Example[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [selectedId, setSelectedId] = useState(() => readHash().experiment);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedRunId, setSelectedRunId] = useState(() => readHash().run);
  const [view, setView] = useState<View>(() => readHash().view ?? "build");
  const [error, setError] = useState<string | null>(null);
  // An element in the top bar where the builder draws its buttons
  const [toolbar, setToolbar] = useState<HTMLDivElement | null>(null);
  // Whether the builder has unsaved edits, which leaving the experiment would lose
  const hasUnsavedEdits = useRef(false);
  const onDirtyChange = useCallback((dirty: boolean) => {
    hasUnsavedEdits.current = dirty;
  }, []);
  // The managers the builder's spec needs to train and doesn't have. The Train form warns about them.
  const [missingManagers, setMissingManagers] = useState<string[]>([]);

  /** Ask before losing unsaved edits. Returns true when there are none, or the user accepts. */
  const confirmLeave = () => !hasUnsavedEdits.current || confirm("The spec has unsaved changes. Leave it anyway?");

  const loadExperiments = useCallback(async () => {
    try {
      const listing = await api.experiments();
      setExperiments(listing.experiments);
      setExamples(listing.examples);
      setLoaded(true);
      // Keep the selected experiment if it still exists. Otherwise select the first spec. A
      // workspace with only code selects nothing, which shows the form for a first spec.
      const firstSpec = listing.experiments.find(({ kind }) => kind === "spec");
      setSelectedId((current) => {
        const stillExists = listing.experiments.some(({ id }) => id === current);
        return stillExists ? current : firstSpec?.id;
      });
    } catch (error) {
      setError(errorMessage(error));
    }
  }, []);

  useEffect(() => {
    const loadWorkspace = async () => {
      try {
        const info = await api.workspace();
        setShownWorkspace(info.workspace);
        setWorkspaceInfo(info);
      } catch (error) {
        setError(errorMessage(error));
      }
    };
    loadWorkspace();
  }, []);

  const workspace = workspaceInfo?.workspace;
  // This depends on workspaceInfo and not only its path, so that opening the same workspace
  // again reloads its experiments
  useEffect(() => {
    if (workspaceInfo?.workspace) loadExperiments();
  }, [workspaceInfo, loadExperiments]);

  /** Show another workspace. It has none of this one's experiments or runs, so clear them. */
  const openedWorkspace = (info: WorkspaceInfo) => {
    hasUnsavedEdits.current = false;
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
    const checkWorkspace = async () => {
      const info = await api.workspace().catch(() => null);
      if (!info) return;
      if (info.workspace === workspace) {
        // needs_trust changes when code is added to the workspace, or trusted in another tab
        setWorkspaceInfo((shown) => (shown?.needs_trust === info.needs_trust ? shown : info));
        return;
      }
      if (hasUnsavedEdits.current) {
        setError(
          `The studio switched to ${info.workspace}, so your edits here can't be saved. Switch back to ${workspace} to save them.`,
        );
        return;
      }
      openedWorkspace(info);
    };
    const timer = setInterval(checkWorkspace, REFRESH_MS);
    return () => clearInterval(timer);
  }, [workspace]);

  const switchWorkspace = () => {
    const mayLeave = confirmLeave();
    if (mayLeave) setSwitching(true);
  };

  const experiment = experiments.find(({ id }) => id === selectedId);
  const hasSpecs = experiments.some(({ kind }) => kind === "spec");
  // Only a spec has a builder
  const shownView: View = experiment?.kind === "spec" ? view : "runs";

  const selectExperiment = (id: string, nextView?: View) => {
    const mayLeave = id === selectedId || confirmLeave();
    if (!mayLeave) return;
    hasUnsavedEdits.current = false;
    navigate();
    setSelectedId(id);
    setSelectedRunId(undefined);
    if (nextView) setView(nextView);
  };

  // Back and Forward change the URL, so show what the new URL says
  useEffect(() => {
    const onPopState = () => {
      const next = readHash();
      const isSameExperiment = next.experiment === selectedId;
      const mayLeave = isSameExperiment || confirmLeave();
      if (!mayLeave) {
        stay();
        return;
      }
      if (!isSameExperiment) hasUnsavedEdits.current = false;
      arrived();
      setSelectedId(next.experiment);
      setSelectedRunId(next.run);
      setView(next.view ?? "build");
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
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
      } catch (error) {
        if (current) setError(errorMessage(error));
      }
    };
    loadRuns();
    const timer = setInterval(loadRuns, REFRESH_MS);
    return () => {
      current = false;
      clearInterval(timer);
    };
  }, [selectedId, workspace]);

  // Just after another experiment is picked, the list still holds the last one's runs
  const experimentRuns = runs.filter((run) => run.experiment_id === selectedId);
  // Show the newest run unless the user picked one
  const selectedRun = experimentRuns.find((run) => run.id === selectedRunId) ?? experimentRuns[0];
  useEffect(() => writeHash(selectedId, selectedRun?.id, shownView), [selectedId, selectedRun?.id, shownView]);

  const updateRun = useCallback((run: Run) => {
    setRuns((current) => current.map((other) => (other.id === run.id ? run : other)));
  }, []);

  const runsLabel = experimentRuns.length ? `Runs (${experimentRuns.length})` : "Runs";
  const viewLabels: Record<View, string> = { build: "Build", runs: runsLabel };

  const showNewSpec = async (created: Experiment) => {
    await loadExperiments();
    selectExperiment(created.id, "build");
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
          experiments={experiments}
          examples={examples}
          selected={experiment}
          searching={!loaded && !error}
          onSelect={(id) => selectExperiment(id)}
          onCreated={showNewSpec}
          onSwitchWorkspace={switchWorkspace}
        />
        {experiment?.kind === "spec" && (
          <div className="view-tabs" role="group" aria-label="View">
            {VIEWS.map((choice) => (
              <button
                key={choice}
                aria-pressed={shownView === choice}
                className={`view-tab${shownView === choice ? " selected" : ""}`}
                onClick={() => {
                  navigate();
                  setView(choice);
                }}
              >
                {viewLabels[choice]}
              </button>
            ))}
          </div>
        )}
        <div className="topbar-tools" ref={setToolbar} />
        {experiment && (
          <LaunchForm
            experiment={experiment}
            missingManagers={experiment.kind === "spec" ? missingManagers : []}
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
        {experiment && (
          <>
            {/* The builder stays on the page, hidden, while the runs are shown. That keeps its
                edits and 3D view as they were. */}
            {experiment.kind === "spec" && (
              <div className="builder-host" hidden={shownView !== "build"}>
                <ErrorBoundary key={experiment.id}>
                  <Suspense fallback={<p className="muted">Loading the builder…</p>}>
                    <Builder
                      experiment={experiment}
                      codeAllowed={!workspaceInfo.needs_trust}
                      onDirtyChange={onDirtyChange}
                      onMissingChange={setMissingManagers}
                      onSaved={loadExperiments}
                      toolbar={shownView === "build" ? toolbar : null}
                      onOpen={async (id) => {
                        await loadExperiments();
                        selectExperiment(id);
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
        )}
        {!experiment && loaded && !hasSpecs && (
          <div className="empty welcome">
            <h2>Start your first spec</h2>
            <p className="muted">
              A spec describes a robot's environment: its scene, what it controls and senses, and what it's rewarded
              for.
            </p>
            <div className="welcome-form">
              <NewSpecForm specs={[]} examples={examples} onCreated={showNewSpec} />
            </div>
          </div>
        )}
        {!experiment && loaded && hasSpecs && <div className="empty">Pick an experiment.</div>}
      </main>
    </div>
  );
}

/**
 * Whether a menu that hangs from a button is open. A click outside it closes it. So does Esc,
 * which also puts the focus back on the button.
 */
function usePopover() {
  const [open, setOpen] = useState(false);
  // The element that holds the button and the menu
  const container = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onMouseDown = (event: MouseEvent) => {
      const isInside = container.current?.contains(event.target as Node);
      if (!isInside) setOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      // Stops the builder from closing its inspector as well
      event.preventDefault();
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open]);

  return { open, setOpen, container, button };
}

interface ExperimentPickerProps {
  workspace: string;
  experiments: Experiment[];
  examples: Example[];
  selected?: Experiment;
  /** Whether the experiments are still loading */
  searching: boolean;
  onSelect: (id: string) => void;
  onCreated: (experiment: Experiment) => void;
  onSwitchWorkspace: () => void;
}

/** The open experiment's name, and a menu to open another, make a new spec or switch workspace. */
function ExperimentPicker({
  workspace,
  experiments,
  examples,
  selected,
  searching,
  onSelect,
  onCreated,
  onSwitchWorkspace,
}: ExperimentPickerProps) {
  const { open, setOpen, container, button } = usePopover();
  const [creating, setCreating] = useState(false);
  const specs = experiments.filter(({ kind }) => kind === "spec");
  const codeExperiments = experiments.filter(({ kind }) => kind === "code");
  const emptyLabel = searching ? "Looking for experiments…" : "Pick an experiment";

  const toggle = () => {
    // The menu always opens on the list, not on a form left open last time
    setCreating(false);
    setOpen(!open);
  };
  const pick = (id: string) => {
    setOpen(false);
    onSelect(id);
  };

  return (
    <div className="picker" ref={container}>
      <button ref={button} className="picker-button" onClick={toggle} aria-expanded={open} title={selected?.path}>
        {selected && <span className={`kind kind-${selected.kind}`}>{selected.kind}</span>}
        <span className="picker-name">{selected?.name ?? emptyLabel}</span>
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
            <ExperimentList heading="Spec experiments" experiments={specs} selectedId={selected?.id} onPick={pick} />
            <ExperimentList
              heading="Code experiments"
              experiments={codeExperiments}
              selectedId={selected?.id}
              onPick={pick}
            />
          </nav>
          <div className="picker-foot">
            {creating ? (
              <NewSpecForm
                specs={specs}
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

interface ExperimentListProps {
  heading: string;
  experiments: Experiment[];
  selectedId?: string;
  onPick: (id: string) => void;
}

/** One kind of experiment in the picker's menu. Shows nothing when there are none. */
function ExperimentList({ heading, experiments, selectedId, onPick }: ExperimentListProps) {
  if (!experiments.length) return null;
  return (
    <div className="nav-group">
      <div className="nav-heading">{heading}</div>
      {experiments.map((experiment) => {
        const isSelected = experiment.id === selectedId;
        // An id is the experiment's kind and its path in the workspace, like "spec:specs/go2-walk"
        const relativePath = experiment.id.slice(experiment.id.indexOf(":") + 1);
        return (
          <button
            key={experiment.id}
            className={`nav-item${isSelected ? " selected" : ""}${experiment.unsupported ? " disabled" : ""}`}
            aria-current={isSelected || undefined}
            title={experiment.unsupported ?? experiment.path}
            onClick={() => onPick(experiment.id)}
          >
            <span className="nav-name">{experiment.name}</span>
            <span className="nav-path">{relativePath}</span>
          </button>
        );
      })}
    </div>
  );
}

interface LaunchFormProps {
  experiment: Experiment;
  /** The managers a spec needs to train and doesn't have, to warn about */
  missingManagers: string[];
  onStarted: (run: Run) => void;
  onError: (message: string) => void;
}

/** The Train button. It opens a form that starts a run, with how much to train and on which device. */
function LaunchForm({ experiment, missingManagers, onStarted, onError }: LaunchFormProps) {
  const defaultNumEnvs = experiment.defaults.num_envs ?? DEFAULT_NUM_ENVS;
  const defaultIterations = experiment.defaults.max_iterations ?? DEFAULT_MAX_ITERATIONS;
  const [numEnvs, setNumEnvs] = useState(defaultNumEnvs);
  const [iterations, setIterations] = useState(defaultIterations);
  const [device, setDevice] = useState("gpu");
  const [starting, setStarting] = useState(false);
  const { open, setOpen, container, button } = usePopover();

  // Go back to the defaults when another experiment is picked, or a saved spec changes its own
  useEffect(() => {
    setNumEnvs(defaultNumEnvs);
    setIterations(defaultIterations);
  }, [experiment.id, defaultNumEnvs, defaultIterations]);

  const start = async (event: FormEvent) => {
    event.preventDefault();
    setStarting(true);
    try {
      const run = await api.startRun({
        experiment_id: experiment.id,
        num_envs: numEnvs,
        max_iterations: iterations,
        device,
      });
      onStarted(run);
      setOpen(false);
    } catch (error) {
      onError(errorMessage(error));
    } finally {
      setStarting(false);
    }
  };

  if (experiment.unsupported) {
    return <span className="launch-warning">The studio can't run this experiment: {experiment.unsupported}.</span>;
  }
  return (
    <div className="launch" ref={container}>
      <button ref={button} className="button primary" onClick={() => setOpen(!open)} aria-expanded={open}>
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
              onChange={(event) => setNumEnvs(Number(event.target.value))}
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
              onChange={(event) => setIterations(Number(event.target.value))}
              required
            />
          </label>
          <label>
            Device
            <select className="input" value={device} onChange={(event) => setDevice(event.target.value)}>
              <option value="gpu">GPU</option>
              <option value="cpu">CPU</option>
            </select>
          </label>
          {missingManagers.length > 0 && (
            <div className="launch-missing" role="alert">
              Add these managers first, or the run will fail or learn nothing:
              <ul>
                {missingManagers.map((manager) => (
                  <li key={manager}>{manager}</li>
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

interface NewSpecFormProps {
  /** The workspace's own specs, which a new one can copy */
  specs: Experiment[];
  examples: Example[];
  onCreated: (experiment: Experiment) => void;
  /** Shows a Cancel button. Leave it out where there's nothing to go back to. */
  onCancel?: () => void;
}

function NewSpecForm({ specs, examples, onCreated, onCancel }: NewSpecFormProps) {
  const [name, setName] = useState("");
  // "blank", an example's id or a spec's id, as api.newSpec takes it
  const [startFrom, setStartFrom] = useState("blank");
  const [error, setError] = useState<string | null>(null);

  const create = async (event: FormEvent) => {
    event.preventDefault();
    try {
      const created = await api.newSpec(name.trim(), startFrom);
      onCreated(created);
    } catch (error) {
      setError(errorMessage(error));
    }
  };

  return (
    <form className="new-spec-form" onSubmit={create}>
      <label>
        Name
        <input
          className="input"
          value={name}
          onChange={(event) => setName(event.target.value)}
          autoFocus
          required
          placeholder="go2-walk"
          {...NO_AUTOFILL}
        />
      </label>
      <label>
        Start from
        <select className="input" value={startFrom} onChange={(event) => setStartFrom(event.target.value)}>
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
              {specs.map((spec) => (
                <option key={spec.id} value={spec.id}>
                  A copy of {spec.name}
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

interface RunTabsProps {
  runs: Run[];
  selectedId?: string;
  onSelect: (id: string) => void;
}

/** A button for each of the experiment's runs, with when it was started and how far it is. */
function RunTabs({ runs, selectedId, onSelect }: RunTabsProps) {
  return (
    <div className="run-tabs" role="group" aria-label="Runs">
      {runs.map((run) => {
        const isSelected = run.id === selectedId;
        const created = fromEpochSeconds(run.created_at).toLocaleString(undefined, {
          dateStyle: "short",
          timeStyle: "short",
        });
        return (
          <button
            key={run.id}
            aria-pressed={isSelected}
            className={`run-tab${isSelected ? " selected" : ""}`}
            onClick={() => onSelect(run.id)}
          >
            <span
              className={`dot status-${run.status}${isActive(run) ? " pulse" : ""}`}
              role="img"
              aria-label={run.status}
              title={run.status}
            />
            <span>{created}</span>
            <span className="muted">
              {run.iteration}/{run.total_iterations ?? run.max_iterations}
            </span>
          </button>
        );
      })}
    </div>
  );
}
