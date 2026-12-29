// Building a spec: its managers, scene and sensors, with the robot in 3D
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CodeRequest } from "../code/templates";
import { FormContext } from "../forms/formContext";
import { usePosing } from "../robot/usePosing";
import type { ViewHandle } from "../robot/view";
import type { Experiment, SpecProblem } from "../shared/api";
import { BuilderBody } from "./BuilderBody";
import { BuilderContext } from "./BuilderContext";
import { BuilderToolbar } from "./BuilderToolbar";
import { JsonView } from "./JsonView";
import { pageSelection } from "./pageSelection";
import { useBuildCheck } from "./useBuildCheck";
import { useBuilderPanels } from "./useBuilderPanels";
import { useEscapeKey, useSaveAndUndoKeys } from "./useBuilderShortcuts";
import { useCatalog } from "./useCatalog";
import { useFormContextValue } from "./useFormContextValue";
import { useMissingManagers } from "./useMissingManagers";
import { usePointedNames } from "./usePointedNames";
import { usePopover } from "./usePopover";
import { useProblems } from "./useProblems";
import { useRobotPreview } from "./useRobotPreview";
import { useSceneActions } from "./useSceneActions";
import { useSpecFile, useUnsavedWarning } from "./useSpecFile";
import { useSpecHistory } from "./useSpecHistory";

// The code editor brings CodeMirror, which is large, so only load it when it's first opened
const CodeEditor = lazy(() => import("../code/CodeEditor"));

interface BuilderProps {
  experiment: Experiment;
  /** Whether the workspace is trusted, so its own Python code can run */
  codeAllowed: boolean;
  onDirtyChange: (dirty: boolean) => void;
  /** Called with the managers that are missing and needed to train, worded as in NEEDED_TO_TRAIN */
  onMissingChange: (missing: string[]) => void;
  /** The place in the top bar for the builder's buttons, or null while the builder is hidden */
  toolbar: HTMLElement | null;
  /** Open another experiment, like the code a spec was exported to */
  onOpen: (experimentId: string) => void;
  /** Called after a save, which can change the experiment's name and training defaults */
  onSaved: () => void;
}

export function Builder({
  experiment,
  codeAllowed,
  onDirtyChange,
  onMissingChange,
  toolbar,
  onOpen,
  onSaved,
}: BuilderProps) {
  // The spec as edited, and what the server says about it
  const history = useSpecHistory();
  const { spec, specRef, edit, reset, undo, redo } = history;
  const catalog = useCatalog(experiment.id, spec, codeAllowed);
  const { registry, reread: rereadCatalog } = catalog;
  const [problems, setProblems] = useProblems(experiment.id, spec, codeAllowed);
  const robot = useRobotPreview(experiment.id, spec?.scene.robot);
  const { posing, posed } = usePosing(experiment.id, spec, robot.preview, robot.ready, edit);

  const panels = useBuilderPanels(experiment.id);
  const { select, goBack } = panels;
  const selection = pageSelection(panels.selection, spec, registry);
  const { pointed, pointAt } = usePointedNames(selection);
  const { addSensor, addManager, ...actions } = useSceneActions(spec, registry, edit, select);

  // What's open over the page
  const [codeRequest, setCodeRequest] = useState<CodeRequest | null>(null);
  const [showJson, setShowJson] = useState(false);
  const exportPanel = usePopover();
  const problemList = usePopover();

  const onFileSaved = useCallback(
    (errors: SpecProblem[]) => {
      setProblems(errors);
      onSaved();
    },
    [setProblems, onSaved],
  );
  const file = useSpecFile({
    experimentId: experiment.id,
    spec,
    specRef,
    reset,
    edit,
    onSaved: onFileSaved,
    onReplaced: rereadCatalog,
  });
  const { dirty, save } = file;
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);
  useMissingManagers(spec, registry, onMissingChange);
  useUnsavedWarning(dirty);
  const buildCheck = useBuildCheck({ experimentId: experiment.id, spec, dirty, save });

  // Esc closes the problem list first, and otherwise goes back from what's selected
  const problemsOpen = problemList.isOpen && problems.length > 0;
  useEscapeKey(problemsOpen ? problemList.closeToButton : goBack);
  const root = useRef<HTMLDivElement>(null);
  useSaveAndUndoKeys({ root, save, undo, redo });

  const formContext = useFormContextValue({
    spec,
    registry,
    problems,
    codeModules: catalog.modules,
    openCode: setCodeRequest,
    preview: robot.preview,
    pointAt,
    select,
  });
  const view = useRef<ViewHandle | null>(null);
  const builder = useMemo(
    () =>
      spec && {
        experimentId: experiment.id,
        spec,
        edit,
        registry,
        preview: posed,
        posing,
        view,
        selection,
        select,
        addSensor,
        addManager,
      },
    [experiment.id, spec, edit, registry, posed, posing, selection, select, addSensor, addManager],
  );

  /** After a module is saved, import it if the spec doesn't yet, and read the catalog again. */
  const onCodeSaved = (module: string) => {
    const alreadyImported = specRef.current?.imports?.includes(module);
    if (!alreadyImported) {
      edit((draft) => {
        draft.imports = [...(draft.imports ?? []), module];
      });
    }
    rereadCatalog();
  };

  if (file.loadError) return <div className="banner error">{file.loadError}</div>;
  if (!builder) return <p className="muted">Loading the spec…</p>;
  return (
    <BuilderContext.Provider value={builder}>
      <FormContext.Provider value={formContext}>
        <div className="builder" ref={root}>
          {toolbar &&
            createPortal(
              <BuilderToolbar
                history={history}
                file={file}
                buildCheck={buildCheck}
                catalogError={catalog.error}
                problemList={problemList}
                exportPanel={exportPanel}
                onShowJson={() => setShowJson(true)}
                onOpenExperiment={onOpen}
              />,
              toolbar,
            )}
          <BuilderBody panels={panels} actions={actions} robot={robot} buildCheck={buildCheck} pointed={pointed} />
        </div>
        {showJson && (
          <JsonView
            spec={builder.spec}
            // A spec experiment's id is "spec:" and then the path of its file
            file={experiment.id.replace(/^spec:/, "")}
            selection={selection}
            dirty={dirty}
            onClose={() => setShowJson(false)}
          />
        )}
        {codeRequest && (
          <Suspense fallback={null}>
            <CodeEditor request={codeRequest} onSaved={onCodeSaved} onClose={() => setCodeRequest(null)} />
          </Suspense>
        )}
      </FormContext.Provider>
    </BuilderContext.Provider>
  );
}
