// Building a spec, one part at a time, beside the robot in 3D
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CodeRequest } from "../code/templates";
import { FormContext } from "../forms/formContext";
import { usePosing } from "../robot/usePosing";
import type { ViewHandle } from "../robot/view";
import { missingParts } from "../parts/missingParts";
import { useIsNarrow } from "../parts/useIsNarrow";
import { useOpenPart } from "../parts/useOpenPart";
import { partNamed } from "../parts/parts";
import { rowKeyOf, specRows } from "../parts/specRows";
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
  /** Called with whether the spec or the code editor has unsaved changes */
  onDirtyChange: (dirty: boolean) => void;
  /** Called with what to add before it can train, like "Add a reward" */
  onMissingChange: (missing: string[]) => void;
  /** The place in the top bar for the builder's buttons, or null while the builder is hidden */
  toolbar: HTMLElement | null;
  /** Open another experiment, like the code a spec was exported to */
  onOpen: (experimentId: string) => void;
  /** Called after a save, which can change the experiment's name and training defaults */
  onSaved: () => void;
  /** Called after a copy of the experiment is made */
  onDuplicated: (copy: Experiment) => void;
  /** Called after the experiment is deleted */
  onDeleted: () => void;
}

export function Builder({
  experiment,
  codeAllowed,
  onDirtyChange,
  onMissingChange,
  toolbar,
  onOpen,
  onSaved,
  onDuplicated,
  onDeleted,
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
  const { select, page, setting } = panels;
  const selection = pageSelection(panels.selection, spec, registry);
  const { pointed, pointAt } = usePointedNames(selection);

  // Everything in the spec, and which part is open
  const { modules } = catalog;
  const rows = useMemo(() => (spec ? specRows(spec, registry) : []), [spec, registry]);
  const part = useOpenPart(page, rows, spec, registry);
  const isNarrow = useIsNarrow();
  const isWide = part !== null && !partNamed(part).showsRobot && !isNarrow;
  const missing = useMemo(() => missingParts(rows, registry), [rows, registry]);
  // Join the list into one string, so the parent is only told when what's missing changes
  const missingText = missing.map(({ todo }) => todo).join("\n");
  useEffect(() => onMissingChange(missingText ? missingText.split("\n") : []), [missingText, onMissingChange]);
  const close = useCallback(() => select(part ? { kind: "part", part } : null), [select, part]);
  const { addSensor, addManager, addObjects, moveSensor } = useSceneActions(spec, registry, edit, select);

  // What's open over the page
  const [codeRequest, setCodeRequest] = useState<CodeRequest | null>(null);
  const [hasUnsavedCode, setHasUnsavedCode] = useState(false);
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
  const hasUnsaved = dirty || hasUnsavedCode;
  useEffect(() => onDirtyChange(hasUnsaved), [hasUnsaved, onDirtyChange]);
  useUnsavedWarning(hasUnsaved);
  const buildCheck = useBuildCheck({ experimentId: experiment.id, dirty, save });

  // Esc closes the problem list first, then a quick look at a link, a joint, the open row, and the panel
  const goBack = () => {
    const openRow = spec && rowKeyOf(page, spec, registry);
    if (selection?.kind === "link" || selection?.kind === "site") select(null);
    else if (selection?.kind === "manager" && selection.item && openRow === `manager:${selection.id}`)
      select({ kind: "manager", id: selection.id });
    // A wide part always has a row open, so there's only the panel to close
    else if (openRow && !isWide) close();
    else if (part) select(null);
  };
  const problemsOpen = problemList.isOpen && problems.length > 0;
  const root = useRef<HTMLDivElement>(null);
  useEscapeKey(root, problemsOpen ? problemList.closeToButton : goBack);
  useSaveAndUndoKeys({ root, save, undo, redo });

  const formContext = useFormContextValue({
    spec,
    registry,
    problems,
    codeModules: modules,
    openCode: setCodeRequest,
    preview: robot.preview,
    pointAt,
    select,
    shownSetting: setting,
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
        close,
        rows,
        addSensor,
        addManager,
        addObjects,
      },
    [
      experiment.id,
      spec,
      edit,
      registry,
      posed,
      posing,
      selection,
      select,
      close,
      rows,
      addSensor,
      addManager,
      addObjects,
    ],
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
  if (!builder) return <p className="muted">Loading the experiment…</p>;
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
                onDuplicated={onDuplicated}
                onDeleted={onDeleted}
              />,
              toolbar,
            )}
          <BuilderBody
            panels={panels}
            part={part}
            isWide={isWide}
            missing={missing}
            robot={robot}
            pointed={pointed}
            onMoveSensor={moveSensor}
          />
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
            <CodeEditor
              request={codeRequest}
              onSaved={onCodeSaved}
              onUnsavedChange={setHasUnsavedCode}
              onClose={() => setCodeRequest(null)}
            />
          </Suspense>
        )}
      </FormContext.Provider>
    </BuilderContext.Provider>
  );
}
