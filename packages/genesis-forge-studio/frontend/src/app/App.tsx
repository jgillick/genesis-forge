import { lazy, Suspense, useCallback, useEffect, useState } from "react";
import type { Experiment, WorkspaceInfo } from "../shared/api";
import { ErrorBoundary } from "../shared/ErrorBoundary";
import { ExperimentPicker } from "./ExperimentPicker";
import { rememberExperiment } from "./lastExperiment";
import { LaunchForm } from "./LaunchForm";
import { writeHash } from "./pageHash";
import type { View } from "./pageHash";
import { QuitDialog } from "./QuitDialog";
import { RunsPage } from "./RunsPage";
import { StoppedPage } from "./StoppedPage";
import { TrustBanner } from "./TrustBanner";
import { useExperiments } from "./useExperiments";
import { useLifetime } from "./useLifetime";
import { useOpenPage } from "./useOpenPage";
import { useRuns } from "./useRuns";
import { useUnsavedEdits } from "./useUnsavedEdits";
import { useWorkspace, useWorkspaceChecks } from "./useWorkspace";
import { ViewTabs } from "./ViewTabs";
import { Welcome } from "./Welcome";
import { WorkspacePicker } from "./WorkspacePicker";

// Load the builder only when a spec is opened, because it brings in three.js, which is large
const Builder = lazy(() => import("../builder/Builder").then((module) => ({ default: module.Builder })));

/** The whole page: the top bar, and the open experiment's builder or runs. */
export function App() {
  const [error, setError] = useState<string | null>(null);
  const unsavedEdits = useUnsavedEdits();
  const { hasEdits, setHasEdits, confirmLeave } = unsavedEdits;
  const { workspaceInfo, showWorkspace, updateTrust } = useWorkspace(setError);
  const workspace = workspaceInfo?.workspace;
  const page = useOpenPage(unsavedEdits);
  const { clearPage } = page;
  const { experiments, examples, loaded, loadExperiments, clearExperiments } = useExperiments(
    workspaceInfo,
    page.setExperimentId,
    setError,
  );
  const { runs, addRun, updateRun, clearRuns } = useRuns(page.experimentId, workspace, setError);
  // Whether the dialog to switch workspaces is open
  const [switching, setSwitching] = useState(false);
  // An element in the top bar where the builder draws its buttons
  const [toolbar, setToolbar] = useState<HTMLDivElement | null>(null);
  // What to add to the builder's spec before it can train
  const [missingParts, setMissingParts] = useState<string[]>([]);

  /** Show another workspace. It has none of this one's experiments or runs, so clear them. */
  const openWorkspace = useCallback(
    (info: WorkspaceInfo) => {
      setHasEdits(false);
      setSwitching(false);
      clearExperiments();
      clearRuns();
      clearPage();
      setError(null);
      showWorkspace(info);
    },
    [setHasEdits, clearExperiments, clearRuns, clearPage, showWorkspace],
  );
  useWorkspaceChecks({ workspace, hasEdits, onTrustChange: updateTrust, onSwitched: openWorkspace, onError: setError });

  const switchWorkspace = () => {
    const mayLeave = confirmLeave();
    if (mayLeave) setSwitching(true);
  };

  const experiment = experiments.find(({ id }) => id === page.experimentId);
  const shownId = experiment?.id;
  useEffect(() => {
    if (workspace && shownId) rememberExperiment(workspace, shownId);
  }, [workspace, shownId]);
  const hasSpecs = experiments.some(({ kind }) => kind === "spec");
  const isSpec = experiment?.kind === "spec";
  // Only a spec has a builder
  const shownView: View = isSpec ? page.view : "runs";
  // The experiment whose runs are on the page, if they are
  const shownRuns = shownView === "runs" ? (page.experimentId ?? null) : null;
  const lifetime = useLifetime(unsavedEdits, shownRuns, setError);
  // Show the newest run unless the user picked one
  const selectedRun = runs.find((run) => run.id === page.runId) ?? runs[0];
  useEffect(
    () => writeHash(page.experimentId, selectedRun?.id, shownView),
    [page.experimentId, selectedRun?.id, shownView],
  );

  const showNewSpec = async (created: Experiment) => {
    await loadExperiments();
    page.openExperiment(created.id, "build");
  };
  /** Open an experiment that was just made, like the code a spec was exported to. */
  const showNewExperiment = async (id: string) => {
    await loadExperiments();
    page.openExperiment(id);
  };

  /** Leave an experiment that was just deleted, along with any unsaved edits to it. */
  const leaveDeleted = async () => {
    setHasEdits(false);
    await loadExperiments();
  };

  if (lifetime.stopped) return <StoppedPage />;
  if (!workspaceInfo) {
    return error ? <div className="banner error">{error}</div> : null;
  }
  if (!workspace) return <WorkspacePicker info={workspaceInfo} onOpened={openWorkspace} />;

  return (
    <div className="layout">
      {switching && (
        <WorkspacePicker info={workspaceInfo} onOpened={openWorkspace} onCancel={() => setSwitching(false)} />
      )}
      {lifetime.asking && <QuitDialog onQuit={lifetime.quit} onCancel={lifetime.stopAsking} />}
      <header className="topbar">
        <span className="brand-mark" title="Genesis Forge Studio" aria-hidden />
        <ExperimentPicker
          workspace={workspace}
          experiments={experiments}
          examples={examples}
          selected={experiment}
          searching={!loaded && !error}
          onSelect={(id) => page.openExperiment(id, "build")}
          onCreated={showNewSpec}
          onSwitchWorkspace={switchWorkspace}
        />
        {isSpec && <ViewTabs view={shownView} runCount={runs.length} onOpen={page.openView} />}
        <div className="topbar-tools" ref={setToolbar} />
        {experiment && (
          <LaunchForm
            experiment={experiment}
            missingParts={isSpec ? missingParts : []}
            onStarted={(run) => {
              addRun(run);
              page.openStartedRun(run.id);
            }}
            onError={setError}
            alerts={lifetime.alerts}
            onAlertsChange={lifetime.setAlerts}
          />
        )}
      </header>

      <main className={`main${shownView === "build" ? " wide" : ""}`}>
        {workspaceInfo.needs_trust && <TrustBanner workspace={workspace} onTrusted={showWorkspace} />}
        {!lifetime.isAnswering && (
          <div className="banner error" role="alert">
            The studio isn't answering, so it may have quit. Open it again from your apps, or run gf-studio. This page
            goes on when it's back.
          </div>
        )}
        {lifetime.isAnswering && error && (
          <div className="banner error" role="alert">
            {error}
            <button className="link" onClick={() => setError(null)}>
              Dismiss
            </button>
          </div>
        )}
        {/* The builder stays on the page, hidden, while the runs are shown. That keeps its edits
            and 3D view as they were. */}
        {experiment && isSpec && (
          <div className="builder-host" hidden={shownView !== "build"}>
            <ErrorBoundary key={experiment.id}>
              <Suspense fallback={<p className="muted">Loading the builder…</p>}>
                <Builder
                  experiment={experiment}
                  codeAllowed={!workspaceInfo.needs_trust}
                  onDirtyChange={setHasEdits}
                  onMissingChange={setMissingParts}
                  onSaved={loadExperiments}
                  onDuplicated={showNewSpec}
                  onDeleted={leaveDeleted}
                  toolbar={shownView === "build" ? toolbar : null}
                  onOpen={showNewExperiment}
                />
              </Suspense>
            </ErrorBoundary>
          </div>
        )}
        {experiment && shownView === "runs" && (
          <RunsPage
            experiment={experiment}
            runs={runs}
            selectedRun={selectedRun}
            closingStopsTraining={lifetime.closingStopsTraining}
            onSelect={page.setRunId}
            onRunChange={updateRun}
          />
        )}
        {!experiment && loaded && !hasSpecs && <Welcome examples={examples} onCreated={showNewSpec} />}
        {!experiment && loaded && hasSpecs && <div className="empty">Pick an experiment.</div>}
      </main>
    </div>
  );
}
