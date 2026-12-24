// Building a spec: its managers, scene and sensors, with the robot in 3D
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, errorMessage } from "../shared/api";
import type {
  CheckResult,
  Experiment,
  ManagerData,
  ObjectShape,
  Registry,
  RobotPreview,
  SensorData,
  SpecData,
  SpecProblem,
} from "../shared/api";
import { actuatorManagers, movableJoints, saveDefaultPose } from "../robot/pose";
import { JsonView } from "./JsonView";
import { PosePanel, usePosing } from "../robot/PosePanel";
import { hashParams, navigate, setHash } from "../app/nav";
import { uniqueName } from "../code/templates";
import type { CodeRequest } from "../code/templates";
import { RobotView } from "../robot/RobotView";
import type { ViewHandle } from "../robot/view";
import type { Mount, Selection } from "./selection";
import { FormContext } from "../forms/formContext";
import type { FormContextValue, NameTarget } from "../forms/formContext";
import { ItemTable } from "../pages/ItemTable";
import { actionColumns, jointsOf, JointTable } from "../pages/JointTable";
import { CommandView } from "../pages/CommandView";
import { ExportCode } from "./ExportCode";
import {
  exactPattern,
  fitsRef,
  isPlainObject,
  managerPath,
  managerType,
  nameMatches,
  newManagerId,
  refTargets,
} from "../shared/spec";
import { managerTitle, NEEDED_TO_TRAIN, Outline, PageSwitcher } from "./Outline";
import { hasJointPage, Inspector } from "../inspectors/Inspectors";
import { groupTitle, itemGroupsOf } from "../pages/items";
import { DEFAULT_EPISODE_SEC } from "../inspectors/SceneInspector";
import {
  onlyLookedAt,
  onTheRobot,
  selectionFor,
  selectionForRef,
  selectionFromHash,
  selectionHashItem,
} from "./selection";
import { useSpecFile } from "./useSpecFile";
import { useSpecHistory } from "./useSpecHistory";
import { useCatalog, useLastBuild, useProblems, useRobotPreview } from "./builderData";
import type { LastBuild } from "./builderData";

// The code editor brings CodeMirror, which is large, so only load it when it's first opened
const CodeEditor = lazy(() => import("../code/CodeEditor"));

// What's open when the URL doesn't say
const FIRST_SELECTION: Selection = { kind: "scene", part: "robot" };

// The pattern a new ray-casting sensor starts with. A lidar sweeps all around.
// Other sensors look down in a grid, like a height scan, if they support one.
const FIRST_PATTERN: Record<string, string> = { Lidar: "SphericalPattern" };
const FALLBACK_PATTERN = "GridPattern";
// The arguments a new sensor's pattern starts with: a 1 m square of rays, 0.1 m apart, straight down
const FIRST_PATTERN_ARGS: Record<string, Record<string, unknown>> = {
  GridPattern: { resolution: 0.1, size: [1.0, 1.0], direction: [0, 0, -1] },
};

// What a new group of objects is called, by its shape
const OBJECT_GROUP_NAMES: Record<ObjectShape, string> = { Box: "boxes", Sphere: "spheres", Cylinder: "cylinders" };

// The most link names to write out over the 3D view. The tooltip always lists them all.
const MAX_LINKS_LISTED = 6;

// The fields that undo their own typing, which are all of them but sliders and checkboxes
const TEXT_FIELDS = "input:not([type=range]):not([type=checkbox]), textarea";

/** Whether an event came from inside an element that the CSS selector matches. */
const cameFromInside = (event: Event, cssSelector: string) =>
  event.target instanceof Element && event.target.closest(cssSelector) !== null;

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
  const { spec, specRef, steps, reset, edit, undo, redo } = useSpecHistory();
  const {
    registry,
    error: registryError,
    modules: codeModules,
    reread: rereadCatalog,
  } = useCatalog(experiment.id, spec, codeAllowed);
  const [problems, setProblems] = useProblems(experiment.id, spec, codeAllowed);
  const {
    preview,
    error: previewError,
    loading: previewLoading,
    stage: previewStage,
    ready,
  } = useRobotPreview(experiment.id, spec?.scene.robot);
  const { posing, posed } = usePosing(experiment.id, spec, preview, ready, edit);
  const { built, remember: rememberBuild } = useLastBuild(experiment.id);

  // The result of the last build check, until it's dismissed
  const [check, setCheck] = useState<CheckResult | "running" | null>(null);

  // What's selected, and how the panels around the 3D view are laid out
  const [selection, setSelection] = useState<Selection>(() => selectionFromHash(experiment.id) ?? FIRST_SELECTION);
  // You can close the inspector to make room for the 3D view. Selecting something opens it again.
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [poseOpen, setPoseOpen] = useState(false);
  // True when you've expanded the 3D view, to keep it large while editing other settings
  const [pinned, setPinned] = useState(false);
  // Changing the selection shrinks the expanded 3D view
  useEffect(() => setPinned(false), [selection]);
  // True once you ask for the page's settings. On a narrow screen the inspector covers the
  // table, so it only opens when asked.
  const [settingsAsked, setSettingsAsked] = useState(false);
  // A phone shows one column at a time. True while that column is the outline.
  const [showOutline, setShowOutline] = useState(false);
  const view = useRef<ViewHandle | null>(null);
  // The joints or links named by the field you're hovering, and by the field you're typing in. The
  // robot shows the hovered field's, or else the focused field's, or else the selection's.
  const [pointed, setPointed] = useState<{ hover: NameTarget | null; focus: NameTarget | null }>({
    hover: null,
    focus: null,
  });

  // What's open over the page: the code editor, the export panel, the problem list and the JSON
  const [coding, setCoding] = useState<CodeRequest | null>(null);
  const [exporting, setExporting] = useState(false);
  const exportButton = useRef<HTMLButtonElement>(null);
  const [showProblems, setShowProblems] = useState(false);
  const problemsOpen = showProblems && problems.length > 0;
  const problemsButton = useRef<HTMLButtonElement>(null);
  const [showJson, setShowJson] = useState(false);

  const specSaved = useCallback(
    (errors: SpecProblem[]) => {
      setProblems(errors);
      onSaved();
    },
    [setProblems, onSaved],
  );
  const {
    loadError,
    dirty,
    saving,
    saveError,
    save,
    conflict,
    takeFileVersion,
    keepMine,
    missing: fileMissing,
  } = useSpecFile({
    experimentId: experiment.id,
    spec,
    specRef,
    reset,
    edit,
    onSaved: specSaved,
    onReplaced: rereadCatalog,
  });
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  const usedTypes = new Set(spec?.managers.map((manager) => managerType(registry, manager)));
  // Before the spec and the catalog are read, no manager can be called missing
  const canTellMissing = spec !== null && registry !== null;
  const missingManagers = Object.entries(NEEDED_TO_TRAIN)
    .filter(([type]) => canTellMissing && !usedTypes.has(type))
    .map(([, description]) => description);
  // Join the list into one string, so the parent is only told when the missing managers change
  const missingText = missingManagers.join("\n");
  useEffect(() => onMissingChange(missingText ? missingText.split("\n") : []), [missingText, onMissingChange]);

  // Have the browser ask before the page closes with unsaved edits
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // What's open is kept in the URL, so a reload opens it again
  useEffect(() => {
    const params = hashParams();
    const item = selectionHashItem(selection);
    if (item) params.set("item", item);
    else params.delete("item");
    setHash(params);
  }, [selection]);
  // Back and Forward change the URL, so open what it names now, if it's still for this spec
  useEffect(() => {
    const onPop = () => {
      const urlExperiment = hashParams().get("experiment");
      if (urlExperiment !== experiment.id) return;
      setSelection(selectionFromHash(experiment.id) ?? FIRST_SELECTION);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [experiment.id]);

  const pointAt = useCallback(
    (how: "hover" | "focus", target: NameTarget | null) => setPointed((previous) => ({ ...previous, [how]: target })),
    [],
  );
  // A field that disappears with the selection never sends mouseleave or blur, so clear both here
  useEffect(() => setPointed({ hover: null, focus: null }), [selection]);

  // The callbacks and key handlers below read the newest selection from this ref
  const selectionRef = useRef(selection);
  selectionRef.current = selection;
  // Clicking a link or site is usually a quick look. Remember what was open before, and go back
  // to it when the link or site is closed.
  const beforeQuickLook = useRef<Selection>(null);

  /** Open something in the inspector. Null closes a quick look, or else clears the selection. */
  const select = useCallback((requested: Selection) => {
    navigate();
    const startsQuickLook = onlyLookedAt(requested);
    const inQuickLook = onlyLookedAt(selectionRef.current);
    let next = requested;
    if (!requested && inQuickLook && beforeQuickLook.current) next = beforeQuickLook.current;

    if (!startsQuickLook) beforeQuickLook.current = null;
    else if (!inQuickLook) beforeQuickLook.current = selectionRef.current;

    setSelection(next);
    setSettingsAsked(false);
    setShowOutline(false);
    if (next) setInspectorOpen(true);
  }, []);

  /** Close the inspector, or go back from a quick look to what was open before it. */
  const closeInspector = useCallback(() => {
    const inQuickLook = onlyLookedAt(selectionRef.current);
    if (inQuickLook && beforeQuickLook.current) select(null);
    else setInspectorOpen(false);
  }, [select]);

  // Esc closes the problem list, or goes from an item back to its manager, or closes the inspector.
  // In a field, Esc only ends the edit.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      const inFieldOrDialog = cameFromInside(event, "input, select, textarea, .modal");
      if (inFieldOrDialog) return;
      if (problemsOpen) {
        setShowProblems(false);
        problemsButton.current?.focus();
        return;
      }
      const current = selectionRef.current;
      if (current?.kind === "manager" && current.item) {
        setSelection({ kind: "manager", id: current.id });
        setSettingsAsked(false);
      } else {
        closeInspector();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closeInspector, problemsOpen]);

  /** Build the environment once, to find problems that only show then. The server builds the saved spec. */
  const runCheck = async () => {
    if (dirty) {
      const didSave = await save();
      if (!didSave) return;
    }
    setCheck("running");
    try {
      const result = await api.checkSpec(experiment.id);
      setCheck(result);
      if (result.ok && spec) rememberBuild({ result, spec });
    } catch (error) {
      setCheck({ ok: false, error: errorMessage(error) });
    }
  };

  // ⌘S saves, ⌘Z undoes, and ⌘⇧Z or ⌘Y redoes. Ctrl works in place of ⌘.
  const saveRef = useRef(save);
  saveRef.current = save;
  const rootRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const saveWithKeys = () => {
      // Some fields only change the spec when you leave them. Leave the focused field and come back
      // to it, so the save includes what the field shows.
      const field = document.activeElement;
      if (field instanceof HTMLElement) {
        field.blur();
        field.focus();
      }
      saveRef.current();
    };
    const onKey = (event: KeyboardEvent) => {
      const hasModifier = event.metaKey || event.ctrlKey;
      if (!hasModifier || event.defaultPrevented) return;
      // A dialog, like the code editor, has keys of its own
      const inDialog = cameFromInside(event, ".modal");
      if (inDialog) return;

      const key = event.key.toLowerCase();
      if (key === "s") {
        event.preventDefault();
        saveWithKeys();
        return;
      }
      if (key !== "z" && key !== "y") return;
      // The builder stays on the page, hidden, while the runs are shown. Don't undo then.
      const isShown = Boolean(rootRef.current?.offsetParent);
      if (!isShown) return;
      // Leave ⌘Z in a text field to the browser, which undoes the typing
      const inTextField = cameFromInside(event, TEXT_FIELDS);
      if (inTextField) return;
      event.preventDefault();
      if (key === "y" || event.shiftKey) redo();
      else undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo, redo]);

  const context: FormContextValue = useMemo(
    () => ({
      registry,
      targets: spec ? refTargets(spec, registry) : [],
      problems,
      code: { modules: codeModules, open: setCoding },
      names: preview
        ? {
            joint: movableJoints(preview).map((joint) => joint.name),
            link: preview.links.map((link) => link.name),
            merged: preview.merged_links ?? [],
          }
        : undefined,
      pointAt,
      open: (ref: string) => select(selectionForRef(ref)),
    }),
    [registry, spec, problems, codeModules, preview, pointAt, select],
  );

  /** After a module is saved, import it if the spec doesn't yet, and read the catalog again. */
  const codeSaved = (module: string) => {
    const alreadyImported = specRef.current?.imports?.includes(module);
    if (!alreadyImported) {
      edit((draft) => {
        draft.imports = [...(draft.imports ?? []), module];
      });
    }
    rereadCatalog();
  };

  if (loadError) return <div className="banner error">{loadError}</div>;
  if (!spec) return <p className="muted">Loading the spec…</p>;

  // A spec experiment's id is "spec:" and then the path of its file
  const specFile = experiment.id.replace(/^spec:/, "");
  const sensors = spec.scene.sensors ?? {};
  const objects = spec.scene.objects ?? {};
  const highlight = highlightedLinks(spec, registry, preview, selection, pointed.hover ?? pointed.focus);

  // The manager that's open, and the name of the item or joint that's open in it
  const selectedIndex =
    selection?.kind === "manager" ? spec.managers.findIndex((manager) => manager.id === selection.id) : -1;
  const selectedManager: ManagerData | undefined = spec.managers[selectedIndex];
  const selectedItem = selection?.kind === "manager" ? (selection.item ?? null) : null;
  const selectedInfo = selectedManager && registry?.managers[selectedManager.class];
  const selectedTitle = selectedManager ? managerTitle(spec, registry, selectedManager).title : "";

  // Some managers have a page in the middle: a table of items, a table of joints, or the ranges of
  // a command manager. The inspector then shows the open item, or else the manager's own settings.
  const groups = itemGroupsOf(selectedManager, registry);
  const jointPage = hasJointPage(selectedManager, registry);
  const commandRange = selectedInfo?.type === "command" ? selectedInfo.params.range?.schema : undefined;
  const hasPage = groups.length > 0 || jointPage || Boolean(commandRange);
  // A contact manager has no page. Its links are shown on the robot.
  const isContactManager = selectedInfo?.type === "contact";

  // Give the most room to the manager's page, unless the 3D view is expanded
  const itemLayout = hasPage && !pinned;
  // Without a page, give it to the 3D view when that's expanded, when the inspector is closed, or
  // when the selection is something you see on or around the robot. Otherwise give it to the settings.
  const sceneLayout = !itemLayout && (pinned || !inspectorOpen || isContactManager || onTheRobot(selection));
  let layout: "items" | "scene" | "editor" = "editor";
  if (itemLayout) layout = "items";
  if (sceneLayout) layout = "scene";
  const switcher = selectedManager && (
    <PageSwitcher
      spec={spec}
      registry={registry}
      current={selectedManager.id}
      onSelect={(id) => select({ kind: "manager", id })}
    />
  );
  // The table is open but no settings were asked for, so a narrow screen keeps the inspector hidden
  const unasked = itemLayout && !selectedItem && !settingsAsked;
  const bodyClasses = [
    "builder-body",
    layout,
    !inspectorOpen && "no-inspector",
    unasked && "unasked",
    showOutline && "phone-outline",
  ];
  /** Open the manager's own settings in the inspector. */
  const showSettings = () => {
    if (!selectedManager) return;
    select({ kind: "manager", id: selectedManager.id });
    setSettingsAsked(true);
  };
  /** Open an item or joint of the manager, or the manager's own settings for null. */
  const selectItem = (item: string | null) => {
    if (item && selectedManager) select({ kind: "manager", id: selectedManager.id, item });
    else showSettings();
  };
  /** On a phone, go back from an item to its manager's settings, and from those to the table. */
  const backToTable = () => {
    if (selectedItem && selectedManager) select({ kind: "manager", id: selectedManager.id });
    else setSettingsAsked(false);
  };
  // The open ActuatorManager, whose default_pos the robot's current pose can be written into
  const poseTarget =
    selectedManager && preview
      ? actuatorManagers(spec, movableJoints(preview)).find((actuators) => actuators.id === selectedManager.id)
      : undefined;
  const canSavePose = Boolean(poseTarget && !poseTarget.unreadable && poseTarget.joints.length && posing.joints);
  const savePose = () => {
    const joints = posing.joints;
    if (!poseTarget || !joints) return;
    edit((draft) => saveDefaultPose(draft, poseTarget, joints));
  };

  const addSensor = (mount: Mount, type: string) => {
    const name = uniqueName(type.toLowerCase(), Object.keys(sensors));
    // On a link, a sensor has offsets of its own. A site already has a link and offsets.
    const sensor: SensorData =
      "site" in mount
        ? { type, site: mount.site }
        : { type, link: mount.link, pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] };
    const patterns = registry?.sensors?.[type]?.patterns ?? [];
    if (patterns.length) {
      const preferred = [FIRST_PATTERN[type], FALLBACK_PATTERN];
      const pattern = preferred.find((name) => patterns.includes(name)) ?? patterns[0];
      sensor.options = { pattern: { type: pattern, ...FIRST_PATTERN_ARGS[pattern] } };
    }
    edit((draft) => {
      draft.scene.sensors = { ...(draft.scene.sensors ?? {}), [name]: sensor };
    });
    select({ kind: "sensor", name });
  };
  const moveSensor = (name: string, pos: number[], euler: number[]) =>
    edit((draft) => {
      const sensor = draft.scene.sensors?.[name];
      if (!sensor) return;
      sensor.pos_offset = pos;
      sensor.euler_offset = euler;
    });

  const addObjects = (shape: ObjectShape) => {
    const name = uniqueName(OBJECT_GROUP_NAMES[shape], Object.keys(objects));
    edit((draft) => {
      draft.scene.objects = { ...(draft.scene.objects ?? {}), [name]: { shape } };
    });
    select({ kind: "object", name });
  };

  const addManager = (className: string) => {
    const takenIds = spec.managers.map((manager) => manager.id);
    const id = newManagerId(className, takenIds);
    // Fill in each required reference that only one thing fits, like the actuators for a
    // PowerMonitor, so the new manager doesn't start with a problem. Leave out the ground, which
    // fits wherever the robot does but is rarely what's meant.
    const targets = refTargets(spec, registry).filter((target) => target.id !== "terrain");
    const args: Record<string, unknown> = {};
    for (const [name, param] of Object.entries(registry?.managers[className]?.params ?? {})) {
      const allowed = param.schema["x-ref"];
      const fitting = allowed ? targets.filter((target) => fitsRef(target, allowed)) : [];
      if (param.required && fitting.length === 1) args[name] = { $ref: fitting[0].id };
    }
    edit((draft) => {
      draft.managers.push({ id, class: className, args });
    });
    select({ kind: "manager", id });
  };

  // The extra columns of an observation table: each item's size, which only a build can tell
  const observationProps = (manager: ManagerData, param: string) => ({
    sizes: observationSizes(manager, param, built),
    history: typeof manager.args.history_len === "number" ? manager.args.history_len : 1,
    onCheck: runCheck,
    checking: check === "running",
  });
  const itemCount = groups.reduce((count, { param }) => {
    const items = selectedManager?.args[param] ?? {};
    return count + Object.keys(items).length;
  }, 0);
  const episodeSec =
    spec.env && "max_episode_length_sec" in spec.env
      ? (spec.env.max_episode_length_sec as number | null)
      : DEFAULT_EPISODE_SEC;

  let saveStateText = "Saved";
  if (dirty) saveStateText = "Unsaved";
  if (saving) saveStateText = "Saving…";

  return (
    <FormContext.Provider value={context}>
      <div className="builder" ref={rootRef}>
        {toolbar &&
          createPortal(
            <div className="builder-tools">
              <button className="icon-button" onClick={undo} disabled={!steps.undo} title="Undo (⌘Z)" aria-label="Undo">
                <HistoryIcon />
              </button>
              <button
                className="icon-button"
                onClick={redo}
                disabled={!steps.redo}
                title="Redo (⌘⇧Z)"
                aria-label="Redo"
              >
                <HistoryIcon redo />
              </button>
              <button
                ref={problemsButton}
                className={`status-button${problems.length ? " has-problems" : ""}`}
                onClick={() => problems.length && setShowProblems(!showProblems)}
                aria-expanded={problemsOpen}
                title={problems.length ? "Show the problems" : undefined}
              >
                <span className={`dot ${dirty ? "status-queued" : "status-completed"}`} aria-hidden />
                {saveStateText}
                <span className="muted">·</span>
                {problems.length ? `${problems.length} problem${problems.length > 1 ? "s" : ""}` : "no problems"}
              </button>
              {registryError && (
                <span className="bad tool-error" title={registryError}>
                  Couldn't read the catalog
                </span>
              )}
              {saveError && (
                <span className="bad tool-error" title={saveError}>
                  Not saved
                </span>
              )}
              <button className="button ghost" onClick={() => setShowJson(true)} title="The spec as JSON, read only">
                {"{ }"} JSON
              </button>
              <button
                className="button ghost"
                onClick={runCheck}
                disabled={check === "running"}
                title="Build the environment once, on the CPU, to find what only building it shows"
              >
                {check === "running" ? "Building…" : "Check build"}
              </button>
              <button
                ref={exportButton}
                className="button ghost"
                onClick={() => setExporting(!exporting)}
                aria-expanded={exporting}
                title="Write the spec as a project of plain Python, to go on in code"
              >
                Export to code
              </button>
              {dirty && (
                <button className="button secondary" onClick={save} disabled={saving} title="⌘S">
                  Save
                </button>
              )}
              {problemsOpen && (
                <ul className="popover problem-list">
                  {problems.map((problem, index) => (
                    <li key={index}>
                      <button
                        onClick={() => {
                          select(selectionFor(problem.where, spec));
                          setShowProblems(false);
                        }}
                      >
                        <span className="mono">{problem.where}</span> {problem.message}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {check && check !== "running" && <CheckBanner result={check} onClose={() => setCheck(null)} />}
              {fileMissing && (
                <div className="popover check-banner disk-change" role="alert">
                  <div>
                    <strong>The spec's file is gone.</strong> It was moved or deleted, or isn't a spec anymore. To keep
                    your edits, put the file back and save, or copy them from {"{ }"} JSON.
                  </div>
                </div>
              )}
              {conflict && !fileMissing && (
                <div className="popover check-banner disk-change" role="alert">
                  <div>
                    <strong>The spec's file changed</strong> while you had edits that aren't saved, maybe by an AI
                    assistant.
                  </div>
                  <div className="disk-change-actions">
                    <button
                      className="button secondary"
                      onClick={() => takeFileVersion(conflict)}
                      title="Undo takes you back to your edits"
                    >
                      Load it
                    </button>
                    <button
                      className="button ghost"
                      onClick={() => keepMine(conflict)}
                      title="Saving replaces the file with your edits"
                    >
                      Keep mine
                    </button>
                  </div>
                </div>
              )}
              {exporting && (
                <ExportCode
                  experimentId={experiment.id}
                  dirty={dirty}
                  problems={problems.length}
                  onOpen={onOpen}
                  onClose={() => {
                    setExporting(false);
                    exportButton.current?.focus();
                  }}
                />
              )}
            </div>,
            toolbar,
          )}

        <div className={bodyClasses.filter(Boolean).join(" ")}>
          {/* A phone shows one column at a time, so each column has a button back to the one before */}
          {!showOutline && (
            <nav className="phone-back">
              {itemLayout && !unasked ? (
                <button className="link-button" onClick={backToTable}>
                  ‹ {selectedTitle}
                </button>
              ) : (
                <button className="link-button" onClick={() => setShowOutline(true)}>
                  ‹ {spec.name}
                </button>
              )}
            </nav>
          )}
          <Outline
            spec={spec}
            registry={registry}
            problems={problems}
            selection={selection}
            onSelect={select}
            onAddSensor={(type) => addSensor({ link: preview?.links[0]?.name ?? null }, type)}
            onAddObjects={addObjects}
            onAddManager={addManager}
          />
          {itemLayout && jointPage && selectedManager && (
            <main className="item-host">
              <JointTable
                title={selectedTitle}
                manager={selectedManager}
                params={selectedInfo?.params ?? {}}
                joints={preview ? jointsOf(selectedManager, spec, registry, movableJoints(preview)) : null}
                empty={
                  selectedInfo?.type === "action"
                    ? "It picks none of its actuator manager's joints."
                    : "Its joint names match none of the robot's joints."
                }
                derived={actionColumns(selectedManager, spec, registry, preview)}
                switcher={switcher}
                selected={selectedItem}
                onSelect={selectItem}
              />
            </main>
          )}
          {itemLayout && commandRange && selectedManager && (
            <main className="item-host">
              <CommandView
                title={selectedTitle}
                manager={selectedManager}
                schema={commandRange}
                onShowSettings={showSettings}
                switcher={switcher}
                onChange={(range) =>
                  edit((draft) => {
                    draft.managers[selectedIndex].args.range = range;
                  })
                }
              />
            </main>
          )}
          {itemLayout && !jointPage && groups.length > 0 && selectedManager && (
            <main className="item-host">
              {groups.map(({ param, item }, index) => (
                <ItemTable
                  key={param}
                  title={selectedTitle}
                  // An event manager has several groups. Each is a section of the page, under one title.
                  section={
                    groups.length > 1 ? { title: groupTitle(param), first: index === 0, total: itemCount } : undefined
                  }
                  managerId={selectedManager.id}
                  managerClass={selectedManager.class}
                  item={item}
                  value={selectedManager.args[param]}
                  path={`${managerPath(selectedIndex, selectedManager.id)}.${param}`}
                  switcher={switcher}
                  {...(selectedInfo?.type === "observation" && observationProps(selectedManager, param))}
                  episodeSec={episodeSec}
                  selected={selectedItem}
                  onSelect={selectItem}
                  onChange={(items) =>
                    edit((draft) => {
                      draft.managers[selectedIndex].args[param] = items;
                    })
                  }
                />
              ))}
            </main>
          )}
          <div className="viewer-host">
            <RobotView
              viewRef={view}
              preview={posed}
              loading={previewLoading}
              stage={previewStage}
              error={previewError}
              sensors={sensors}
              objects={objects}
              selection={selection}
              onSelect={select}
              highlight={highlight}
              onAddSensor={addSensor}
              onMoveSensor={moveSensor}
            />
            {!sceneLayout && (
              // This button covers the whole small view, so a click enlarges it and doesn't turn the robot
              <button
                className="mini-expand"
                onClick={() => setPinned(true)}
                title="Show the robot large"
                aria-label="Show the robot large"
              />
            )}
            {/* The pose sliders sit over the 3D view, so you can watch the robot while you move them */}
            {posed && (
              <div className={`pose-float${poseOpen ? " open" : ""}`}>
                <button
                  className="panel-title as-button"
                  onClick={() => setPoseOpen(!poseOpen)}
                  aria-expanded={poseOpen}
                >
                  <span>Pose</span>
                  <span className="muted">{poseOpen ? "Hide" : "Show"}</span>
                </button>
                {poseOpen && (
                  <div className="pose-float-body">
                    <PosePanel spec={spec} preview={posed} posing={posing} edit={edit} />
                  </div>
                )}
              </div>
            )}
          </div>
          {/* The 3D view cuts off what's outside it. These sit above the small view, so they're not in it. */}
          <div className="viewer-actions">
            {isContactManager && sceneLayout && selectedManager && preview && (
              <ContactLinks manager={selectedManager} links={preview.links.map((link) => link.name)} />
            )}
            {poseTarget && (
              <button
                className="button secondary"
                disabled={!canSavePose}
                title={
                  poseTarget.unreadable ??
                  `Write the robot's current pose, as Pose sets it, into ${poseTarget.id}'s default_pos`
                }
                onClick={savePose}
              >
                Use current pose
              </button>
            )}
            {sceneLayout && pinned && !onTheRobot(selection) && (
              <button className="button secondary" onClick={() => setPinned(false)} title="Give the settings the room">
                Shrink the robot
              </button>
            )}
          </div>
          {inspectorOpen && (
            <aside className={`inspector${layout === "editor" ? " wide" : ""}`}>
              {layout !== "editor" && (
                <button
                  className="icon-button inspector-close"
                  aria-label="Close the inspector"
                  title="Close (Esc)"
                  onClick={closeInspector}
                >
                  ×
                </button>
              )}
              <Inspector
                view={view}
                experimentId={experiment.id}
                spec={spec}
                registry={registry}
                preview={posed}
                posing={posing}
                selection={selection}
                onSelect={select}
                edit={edit}
                onAddSensor={addSensor}
                drawn={itemLayout && commandRange ? "range" : undefined}
              />
            </aside>
          )}
        </div>
      </div>
      {showJson && (
        <JsonView spec={spec} file={specFile} selection={selection} dirty={dirty} onClose={() => setShowJson(false)} />
      )}
      {coding && (
        <Suspense fallback={null}>
          <CodeEditor
            experimentId={experiment.id}
            request={coding}
            spec={spec}
            joints={posing.joints}
            onSaved={codeSaved}
            onClose={() => setCoding(null)}
          />
        </Suspense>
      )}
    </FormContext.Provider>
  );
}

/** Says over the robot which links a contact manager watches. Those links are tinted there too. */
function ContactLinks({ manager, links }: { manager: ManagerData; links: string[] }) {
  const linkNames = manager.args.link_names;
  // Without link names, a contact manager watches every link
  const patterns = linkNames == null ? null : stringsIn(linkNames);
  const watched = patterns ? links.filter((name) => patterns.some((pattern) => nameMatches(pattern, name))) : links;
  const canListAll = watched.length > 0 && watched.length <= MAX_LINKS_LISTED;
  return (
    <div className="contact-links" title={watched.join(", ")}>
      <strong>{manager.id}</strong>{" "}
      {patterns ? (
        <>
          watches {watched.length} link{watched.length === 1 ? "" : "s"}
          {canListAll && <span className="mono">: {watched.join(", ")}</span>}
          {!watched.length && <span className="bad">. Its link names match none of the robot's.</span>}
        </>
      ) : (
        "watches every link"
      )}
    </div>
  );
}

/** An argument that's a string or a list of strings, as a list. Anything else in it is left out. */
function stringsIn(value: unknown): string[] {
  if (typeof value === "string") return [value];
  return Array.isArray(value) ? value.filter((entry): entry is string => typeof entry === "string") : [];
}

/**
 * The links to tint in the 3D view. A field you point at comes first, so you can check a pattern
 * as you write it. Otherwise it's the links of the selected actuator or contact manager, or else
 * of every contact manager.
 */
function highlightedLinks(
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
  selection: Selection,
  pointed: NameTarget | null,
): string[] {
  if (!preview) return [];
  const matchesAny = (patterns: string[], name: string) => patterns.some((pattern) => nameMatches(pattern, name));
  const linksMatching = (patterns: string[]) =>
    preview.links.map((link) => link.name).filter((name) => matchesAny(patterns, name));
  // A joint is shown by the link it moves
  const linksOfJoints = (patterns: string[]) =>
    preview.joints.filter((joint) => matchesAny(patterns, joint.name)).map((joint) => joint.link);

  if (pointed) return pointed.kind === "joint" ? linksOfJoints(pointed.patterns) : linksMatching(pointed.patterns);
  // The 3D view already colors a selected link or site, so don't tint others beside it
  const isQuickLook = onlyLookedAt(selection);
  if (isQuickLook) return [];

  if (selection?.kind === "manager") {
    const selected = spec.managers.find((manager) => manager.id === selection.id);
    const type = selected && managerType(registry, selected);
    // The selected joint, or else every joint the manager drives
    if (type === "actuator" && selection.item) return linksOfJoints([exactPattern(selection.item)]);
    if (type === "actuator") return linksOfJoints(stringsIn(selected?.args.joint_names));
    if (type === "contact") return linksMatching(stringsIn(selected?.args.link_names));
  }
  const contactManagers = spec.managers.filter((manager) => managerType(registry, manager) === "contact");
  return linksMatching(contactManagers.flatMap((manager) => stringsIn(manager.args.link_names)));
}

/** Each observation's size in the last build, or null if the item is new or its function has changed. */
function observationSizes(manager: ManagerData, param: string, built: LastBuild | null): Record<string, number | null> {
  const items = isPlainObject(manager.args[param]) ? manager.args[param] : {};
  const builtItems = built?.spec.managers.find((other) => other.id === manager.id)?.args[param];
  const builtSizes = built?.result.observation_items?.[manager.id] ?? {};
  // Only the function decides the size. The scale, noise and clip don't change it.
  const functionOf = (item: unknown) => (isPlainObject(item) ? JSON.stringify([item.fn, item.params]) : null);

  const sizes: Record<string, number | null> = {};
  for (const [key, item] of Object.entries(items)) {
    const isUnchanged = isPlainObject(builtItems) && functionOf(builtItems[key]) === functionOf(item);
    sizes[key] = isUnchanged && key in builtSizes ? builtSizes[key] : null;
  }
  return sizes;
}

/** The undo arrow, which curves back to the left. Redo is its mirror image. */
function HistoryIcon({ redo = false }: { redo?: boolean }) {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
      style={redo ? { transform: "scaleX(-1)" } : undefined}
    >
      <path d="M9 14 4 9l5-5" />
      <path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11" />
    </svg>
  );
}

/** The result of a build check: the sizes of what was built, or the error. */
function CheckBanner({ result, onClose }: { result: CheckResult; onClose: () => void }) {
  return (
    <div className={`popover check-banner ${result.ok ? "ok" : "error"}`}>
      <div>
        {result.ok ? (
          <>
            <strong>It builds.</strong> {result.actions} actions
            {Object.entries(result.observations ?? {}).map(([name, size]) => (
              <span key={name}>
                , {size} observations in <span className="mono">{name}</span>
              </span>
            ))}
            .
          </>
        ) : (
          <>
            <strong>It doesn't build.</strong> <span className="mono">{result.error}</span>
            {result.output && (
              <details>
                <summary>Traceback</summary>
                <pre>{result.output}</pre>
              </details>
            )}
          </>
        )}
      </div>
      <button className="link" onClick={onClose}>
        Dismiss
      </button>
    </div>
  );
}
