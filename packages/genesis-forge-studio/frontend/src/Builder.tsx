// Building a spec: its managers, scene and sensors, with the robot in 3D
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, CheckResult, errorMessage, Experiment, ManagerData, Registry, RobotPreview, SensorData, SpecData } from "./api";
import { actuatorManagers, movableJoints, saveDefaultPose } from "./pose";
import { JsonView } from "./JsonView";
import { PosePanel, usePosing } from "./PosePanel";
import { hashParams, navigate, setHash } from "./nav";
import { CodeRequest } from "./templates";
import { Mount, RobotView, Selection, ViewHandle } from "./RobotView";
import { FormContext, FormContextValue, NameTarget } from "./formContext";
import { ItemTable } from "./ItemTable";
import { actionColumns, jointsOf, JointTable } from "./JointTable";
import { CommandView } from "./CommandView";
import { ExportCode } from "./ExportCode";
import { exactPattern, fitsRef, fullMatch, isPlainObject, managerPath, managerType, nameMatches, newManagerId, refTargets } from "./spec";
import { managerTitle, NEEDED_TO_TRAIN, Outline, PageSwitcher } from "./Outline";
import { hasJointPage, Inspector } from "./Inspectors";
import { groupTitle, itemGroupsOf } from "./items";
import { DEFAULT_EPISODE_SEC } from "./SceneInspector";
import { onlyLookedAt, onTheRobot, selectionFor, selectionFromHash, selectionHashItem } from "./selection";
import { useSpecHistory } from "./useSpecHistory";
import { LastBuild, useCatalog, useLastBuild, useProblems, useRobotPreview } from "./builderData";

// The editor brings CodeMirror, so it's loaded the first time it's opened
const CodeEditor = lazy(() => import("./CodeEditor"));

// How often an open spec is compared with its file, which an AI assistant may have changed
const DISK_CHECK_MS = 2000;

// The pattern a new ray-casting sensor starts with. A lidar sweeps all around.
// Other sensors look down in a grid, like a height scan, if they support one.
const FIRST_PATTERN: Record<string, string> = { Lidar: "SphericalPattern" };
const FIRST_PATTERN_ARGS: Record<string, Record<string, unknown>> = {
  GridPattern: { resolution: 0.1, size: [1.0, 1.0], direction: [0, 0, -1] },
};

/** The links a contact manager watches, said over the robot they're lit up on. */
function ContactLinks({ manager, links }: { manager: ManagerData; links: string[] }) {
  const raw = manager.args.link_names;
  const patterns = Array.isArray(raw) ? raw.filter((p): p is string => typeof p === "string") : null;
  // Without link names it watches every link
  const watched = patterns ? links.filter((name) => patterns.some((p) => nameMatches(p, name))) : links;
  return (
    <div className="contact-links" title={watched.join(", ")}>
      <strong>{manager.id}</strong>{" "}
      {patterns ? (
        <>
          watches {watched.length} link{watched.length === 1 ? "" : "s"}
          {watched.length > 0 && watched.length <= 6 && <span className="mono">: {watched.join(", ")}</span>}
          {!watched.length && <span className="bad"> — its link names match none of the robot's</span>}
        </>
      ) : (
        "watches every link"
      )}
    </div>
  );
}

interface BuilderProps {
  experiment: Experiment;
  onDirtyChange: (dirty: boolean) => void;
  /** The managers it can't train without, for Train to warn of, as NEEDED_TO_TRAIN words them */
  onMissingChange: (missing: string[]) => void;
  /** Where in the top bar to put undo, the save state and the like, while the builder shows */
  toolbar: HTMLElement | null;
  /** Open another experiment, like the code a spec was exported to */
  onOpen: (experimentId: string) => void;
}

export function Builder({ experiment, onDirtyChange, onMissingChange, toolbar, onOpen }: BuilderProps) {
  // The spec, as last saved and as edited, and what the server says about it
  const { spec, specRef, steps, reset, edit, undo, redo } = useSpecHistory();
  const [saved, setSaved] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const { registry, error: registryError, modules: codeModules, reread: rereadCatalog } = useCatalog(experiment.id, spec);
  const [problems, setProblems] = useProblems(experiment.id, spec);
  const {
    preview,
    error: previewError,
    loading: previewLoading,
    stage: previewStage,
    ready,
  } = useRobotPreview(experiment.id, spec?.scene.robot);
  const { posing, posed } = usePosing(experiment.id, spec, preview, ready, edit);
  const { built, remember: rememberBuild } = useLastBuild(experiment.id);

  // State for saving the spec and running the build check
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [check, setCheck] = useState<CheckResult | "running" | null>(null);

  // What's selected, and how the panels around the 3D view are laid out
  const [selection, setSelection] = useState<Selection>(() => selectionFromHash(experiment.id) ?? { kind: "scene", part: "robot" });
  // The inspector can be closed to give the 3D view the room, and selecting something opens it
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [poseOpen, setPoseOpen] = useState(false);
  // True when you've expanded the 3D view, to keep it large while editing other settings
  const [pinned, setPinned] = useState(false);
  // Changing the selection ends that
  useEffect(() => setPinned(false), [selection]);
  // True once you ask for the page's settings. On a narrow screen the inspector covers the
  // table, so it only opens when asked.
  const [settingsAsked, setSettingsAsked] = useState(false);
  // Narrower than a phone, one column shows at a time, and the outline is one of them
  const [showOutline, setShowOutline] = useState(false);
  const view = useRef<ViewHandle | null>(null);
  // The joints or links of the field being hovered, or else of the one being typed in, shown on
  // the robot in place of the selection's
  const [pointed, setPointed] = useState<{ hover: NameTarget | null; focus: NameTarget | null }>({
    hover: null,
    focus: null,
  });

  // What's open over it: the code editor on a module of your own, export, problems, the JSON
  const [coding, setCoding] = useState<CodeRequest | null>(null);
  const [exporting, setExporting] = useState(false);
  const [showProblems, setShowProblems] = useState(false);
  const [showJson, setShowJson] = useState(false);

  useEffect(() => {
    api.spec(experiment.id).then(
      ({ spec }) => {
        reset(spec);
        setSaved(JSON.stringify(spec));
      },
      (e) => setLoadError(errorMessage(e)),
    );
  }, [experiment.id, reset]);

  const text = useMemo(() => (spec ? JSON.stringify(spec) : ""), [spec]);
  const dirty = Boolean(spec) && text !== saved;

  // The spec's file, when something else changed it while you had edits of your own
  const [onDisk, setOnDisk] = useState<SpecData | null>(null);
  // Read by the checks below, which shouldn't start over with every edit
  const latest = useRef({ text, saved, dirty, saving: false, ignored: "" });
  latest.current = { ...latest.current, text, saved, dirty };

  /** Take the file's version, as an edit, so undo goes back to what you had. */
  const takeDisk = useCallback(
    (next: SpecData) => {
      edit((draft) => {
        for (const key of Object.keys(draft)) delete (draft as Record<string, unknown>)[key];
        Object.assign(draft, structuredClone(next));
      });
      setSaved(JSON.stringify(next));
      setOnDisk(null);
      rereadCatalog();
    },
    [edit, rereadCatalog],
  );

  // An AI assistant connected to the studio saves specs to their files. A change you
  // haven't made edits over is taken as it is; otherwise you're asked which to keep.
  useEffect(() => {
    const compare = async () => {
      if (document.visibilityState !== "visible" || latest.current.saving) return;
      let next: SpecData;
      try {
        next = (await api.spec(experiment.id)).spec;
      } catch {
        return;
      }
      const now = latest.current;
      const disk = JSON.stringify(next);
      if (now.saving || disk === now.saved || disk === now.ignored) return;
      if (disk === now.text) setSaved(disk);
      else if (!now.dirty) takeDisk(next);
      else setOnDisk(next);
    };
    const timer = window.setInterval(compare, DISK_CHECK_MS);
    window.addEventListener("focus", compare);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", compare);
    };
  }, [experiment.id, takeDisk]);
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);
  // Join the list into one string, so the parent is only told when the missing managers change
  const missing = Object.entries(NEEDED_TO_TRAIN)
    .filter(([type]) => spec && registry && !spec.managers.some((m) => managerType(registry, m) === type))
    .map(([, what]) => what)
    .join("\n");
  useEffect(() => onMissingChange(missing ? missing.split("\n") : []), [missing, onMissingChange]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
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
  // Back and Forward open what the URL they went to names, while it's this spec's
  useEffect(() => {
    const onPop = () => {
      if (hashParams().get("experiment") !== experiment.id) return;
      setSelection(selectionFromHash(experiment.id) ?? { kind: "scene", part: "robot" });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [experiment.id]);

  const pointAt = useCallback(
    (how: "hover" | "focus", target: NameTarget | null) => setPointed((p) => ({ ...p, [how]: target })),
    [],
  );
  const selectionRef = useRef(selection);
  selectionRef.current = selection;
  // A field that's gone with the selection gets no mouseleave or blur to say so
  useEffect(() => setPointed({ hover: null, focus: null }), [selection]);

  // Clicking a link or site is usually a quick look. Remember what was open before, and go
  // back to it when the link or site is closed.
  const beforeLink = useRef<Selection>(null);
  /** Show something in the inspector, opening it if it was closed. */
  const select = useCallback((next: Selection) => {
    navigate();
    const current = selectionRef.current;
    if (onlyLookedAt(next)) {
      if (!onlyLookedAt(current)) beforeLink.current = current;
    } else if (!next && onlyLookedAt(current) && beforeLink.current) {
      next = beforeLink.current;
    }
    if (!onlyLookedAt(next)) beforeLink.current = null;
    setSelection(next);
    setSettingsAsked(false);
    setShowOutline(false);
    if (next) setInspectorOpen(true);
  }, []);
  /** Close the inspector, or go back from a link to what was open before it. */
  const closeInspector = useCallback(() => {
    if (onlyLookedAt(selectionRef.current) && beforeLink.current) select(null);
    else setInspectorOpen(false);
  }, [select]);

  // Esc goes from an item back to its manager, and then closes the inspector, unless it's
  // ending an edit in a field
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if ((e.target as HTMLElement | null)?.closest?.("input, select, textarea, .modal")) return;
      const current = selectionRef.current;
      if (current?.kind === "manager" && current.item) {
        setSelection({ kind: "manager", id: current.id });
        setSettingsAsked(false);
      } else closeInspector();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closeInspector]);

  const save = useCallback(async () => {
    if (!spec) return;
    setSaving(true);
    latest.current.saving = true;
    setSaveError(null);
    try {
      const result = await api.saveSpec(experiment.id, spec);
      setSaved(JSON.stringify(spec));
      setOnDisk(null);
      setProblems(result.errors);
      return true;
    } catch (e) {
      setSaveError(errorMessage(e));
      return false;
    } finally {
      setSaving(false);
      latest.current.saving = false;
    }
  }, [experiment.id, spec, setProblems]);

  // It's the saved spec that's built, so the edits are saved first
  const runCheck = async () => {
    if (dirty && !(await save())) return;
    setCheck("running");
    const checked = spec;
    try {
      const result = await api.checkSpec(experiment.id);
      setCheck(result);
      if (result.ok && checked) rememberBuild({ result, spec: checked });
    } catch (e) {
      setCheck({ ok: false, error: errorMessage(e) });
    }
  };

  // ⌘S saves; ⌘Z undoes, and ⌘⇧Z or Ctrl+Y redoes. Ctrl for Cmd off a Mac.
  const saveRef = useRef(save);
  saveRef.current = save;
  const rootRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.metaKey || e.ctrlKey) || e.defaultPrevented) return;
      // A dialog, like the code editor, has keys of its own
      if ((e.target as HTMLElement | null)?.closest?.(".modal")) return;
      const key = e.key.toLowerCase();
      if (key === "s") {
        e.preventDefault();
        saveRef.current();
        return;
      }
      if (key !== "z" && key !== "y") return;
      // The builder is kept, hidden, while the runs are shown
      if (!rootRef.current?.offsetParent) return;
      // A text field undoes its own typing first, as it would anywhere else
      const target = e.target as HTMLElement | null;
      if (target?.closest?.("input:not([type=range]):not([type=checkbox]), textarea")) return;
      e.preventDefault();
      if (key === "y" || e.shiftKey) redo();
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
            joint: movableJoints(preview).map((j) => j.name),
            link: preview.links.map((l) => l.name),
            merged: preview.merged_links ?? [],
          }
        : undefined,
      pointAt,
      open: (ref: string) => {
        if (ref === "robot" || ref === "terrain") select({ kind: "scene", part: ref });
        else if (ref === "terrain_layout") select({ kind: "scene", part: "terrain" });
        else if (ref.startsWith("sensors.")) select({ kind: "sensor", name: ref.slice("sensors.".length) });
        else select({ kind: "manager", id: ref });
      },
    }),
    [registry, spec, problems, codeModules, preview, pointAt, select],
  );

  /** A module was saved: import it if the spec doesn't yet, and read the catalog again. */
  const codeSaved = (module: string) => {
    if (!specRef.current?.imports?.includes(module)) {
      edit((d) => {
        d.imports = [...(d.imports ?? []), module];
      });
    }
    rereadCatalog();
  };

  if (loadError) return <div className="banner error">{loadError}</div>;
  if (!spec) return <p className="muted">Loading the spec…</p>;

  const sensors = spec.scene.sensors ?? {};
  const highlight = highlightedLinks(spec, registry, preview, selection, pointed.hover ?? pointed.focus);
  // A manager with items, like rewards, or with joints, has them as a table in the middle, and
  // the one selected, or else the manager's own settings, in the inspector
  const selectedIndex = selection?.kind === "manager" ? spec.managers.findIndex((m) => m.id === selection.id) : -1;
  const selectedManager = spec.managers[selectedIndex];
  const groups = itemGroupsOf(selectedManager, registry);
  const jointPage = hasJointPage(selectedManager, registry);
  const selectedInfo = selectedManager && registry?.managers[selectedManager.class];
  // A command manager's ranges are drawn, and a contact manager's links shown on the robot
  const commandRange = selectedInfo?.type === "command" ? selectedInfo.params.range?.schema : undefined;
  const contactPage = selectedInfo?.type === "contact";
  // Show the items table when the manager has items, joints or command ranges, unless the 3D
  // view is expanded
  const itemLayout = (groups.length > 0 || jointPage || Boolean(commandRange)) && !pinned;
  // Otherwise, show the 3D view large when it's expanded, the inspector is closed, or the
  // selection is on the robot, like a contact manager's links. If not, the settings are large.
  const sceneLayout = !itemLayout && (pinned || !inspectorOpen || contactPage || onTheRobot(selection));
  const layout = itemLayout ? "items" : sceneLayout ? "scene" : "editor";
  const switcher = selectedManager && (
    <PageSwitcher spec={spec} registry={registry} current={selectedManager.id} onSelect={(id) => select({ kind: "manager", id })} />
  );
  // The table is open but no settings were asked for, so a narrow screen keeps the inspector
  // hidden
  const unasked = layout === "items" && selection?.kind === "manager" && !selection.item && !settingsAsked;
  const showSettings = () => {
    if (!selectedManager) return;
    select({ kind: "manager", id: selectedManager.id });
    setSettingsAsked(true);
  };
  // The open ActuatorManager, whose default_pos the robot's current pose can be written into
  const poseTarget =
    selection?.kind === "manager" && preview
      ? actuatorManagers(spec, movableJoints(preview)).find((a) => a.id === selection.id)
      : undefined;

  const addSensor = (mount: Mount, type: string) => {
    let name = type.toLowerCase();
    for (let n = 2; name in sensors; n++) name = `${type.toLowerCase()}_${n}`;
    // A site is the sensor's link and offsets
    const sensor: SensorData =
      "site" in mount ? { type, site: mount.site } : { type, link: mount.link, pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] };
    const patterns = registry?.sensors?.[type]?.patterns ?? [];
    if (patterns.length) {
      const pattern = [FIRST_PATTERN[type], "GridPattern"].find((p) => p && patterns.includes(p)) ?? patterns[0];
      sensor.options = { pattern: { type: pattern, ...FIRST_PATTERN_ARGS[pattern] } };
    }
    edit((d) => {
      d.scene.sensors = { ...(d.scene.sensors ?? {}), [name]: sensor };
    });
    select({ kind: "sensor", name });
  };

  return (
    <FormContext.Provider value={context}>
      <div className="builder" ref={rootRef}>
        {toolbar &&
          createPortal(
            <div className="builder-tools">
              <button className="icon-button" onClick={undo} disabled={!steps.undo} title="Undo (⌘Z)" aria-label="Undo">
                <HistoryIcon />
              </button>
              <button className="icon-button" onClick={redo} disabled={!steps.redo} title="Redo (⌘⇧Z)" aria-label="Redo">
                <HistoryIcon redo />
              </button>
              <button
                className={`status-button${problems.length ? " has-problems" : ""}`}
                onClick={() => problems.length && setShowProblems(!showProblems)}
                aria-expanded={showProblems}
                title={problems.length ? "Show the problems" : undefined}
              >
                <span className={`dot ${dirty ? "status-queued" : "status-completed"}`} aria-hidden />
                {saving ? "Saving…" : dirty ? "Unsaved" : "Saved"}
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
              {showProblems && problems.length > 0 && (
                <ul className="popover problem-list">
                  {problems.map((p, i) => (
                    <li key={i}>
                      <button
                        onClick={() => {
                          select(selectionFor(p.where, spec));
                          setShowProblems(false);
                        }}
                      >
                        <span className="mono">{p.where}</span> {p.message}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {check && check !== "running" && <CheckBanner result={check} onClose={() => setCheck(null)} />}
              {onDisk && (
                <div className="popover check-banner disk-change" role="alert">
                  <div>
                    <strong>The spec's file changed</strong> while you had edits that aren't saved, maybe by
                    an AI assistant.
                  </div>
                  <div className="disk-change-actions">
                    <button className="button secondary" onClick={() => takeDisk(onDisk)} title="Undo takes you back to your edits">
                      Load it
                    </button>
                    <button
                      className="button ghost"
                      onClick={() => {
                        latest.current.ignored = JSON.stringify(onDisk);
                        setOnDisk(null);
                      }}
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
                  onClose={() => setExporting(false)}
                />
              )}
            </div>,
            toolbar,
          )}

        <div
          className={`builder-body ${layout}${inspectorOpen ? "" : " no-inspector"}${unasked ? " unasked" : ""}${
            showOutline ? " phone-outline" : ""
          }`}
        >
          {/* One column at a time on a phone, so each has the way back to the one before it */}
          {!showOutline && (
            <nav className="phone-back">
              {layout === "items" && !unasked && selectedManager ? (
                <button
                  className="link-button"
                  onClick={() =>
                    selection?.kind === "manager" && selection.item
                      ? select({ kind: "manager", id: selectedManager.id })
                      : setSettingsAsked(false)
                  }
                >
                  ‹ {managerTitle(spec, registry, selectedManager).title}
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
            onAddObjects={(shape) => {
              const objects = spec.scene.objects ?? {};
              const base = { Box: "boxes", Sphere: "spheres", Cylinder: "cylinders" }[shape];
              let name = base;
              for (let n = 2; name in objects; n++) name = `${base}_${n}`;
              edit((d) => {
                d.scene.objects = { ...(d.scene.objects ?? {}), [name]: { shape } };
              });
              select({ kind: "object", name });
            }}
            onAddManager={(cls) => {
              const id = newManagerId(cls, spec.managers.map((m) => m.id));
              // A reference it needs is filled in when there's only one thing it could be, like
              // the actuators for a PowerMonitor, so a new manager doesn't start out with a problem.
              // The ground fits wherever the robot does, but is rarely what's meant.
              const targets = refTargets(spec, registry).filter((t) => t.id !== "terrain");
              const args: Record<string, unknown> = {};
              for (const [name, param] of Object.entries(registry?.managers[cls]?.params ?? {})) {
                const allowed = param.schema["x-ref"];
                const fits = allowed ? targets.filter((t) => fitsRef(t, allowed)) : [];
                if (param.required && fits.length === 1) args[name] = { $ref: fits[0].id };
              }
              edit((d) => {
                d.managers.push({ id, class: cls, args });
              });
              select({ kind: "manager", id });
            }}
          />
          {itemLayout && jointPage && selection?.kind === "manager" && (
            <main className="item-host">
              <JointTable
                title={managerTitle(spec, registry, selectedManager).title}
                manager={selectedManager}
                params={registry?.managers[selectedManager.class]?.params ?? {}}
                joints={preview ? jointsOf(selectedManager, spec, registry, movableJoints(preview)) : null}
                empty={
                  selectedInfo?.type === "action"
                    ? "It picks none of its actuator manager's joints."
                    : "Its joint names match none of the robot's joints."
                }
                derived={actionColumns(selectedManager, spec, registry, preview)}
                switcher={switcher}
                selected={selection.item ?? null}
                onSelect={(item) => (item ? select({ kind: "manager", id: selectedManager.id, item }) : showSettings())}
              />
            </main>
          )}
          {itemLayout && commandRange && selection?.kind === "manager" && (
            <main className="item-host">
              <CommandView
                title={managerTitle(spec, registry, selectedManager).title}
                manager={selectedManager}
                schema={commandRange}
                onShowSettings={showSettings}
                switcher={switcher}
                onChange={(range) =>
                  edit((d) => {
                    d.managers[selectedIndex].args.range = range;
                  })
                }
              />
            </main>
          )}
          {itemLayout && !jointPage && groups.length > 0 && selection?.kind === "manager" && (
            <main className="item-host">
              {groups.map(({ param, item }, i) => (
                <ItemTable
                  key={param}
                  title={managerTitle(spec, registry, selectedManager).title}
                  // An event manager's groups each get a section of the page, under one title
                  section={
                    groups.length > 1
                      ? {
                          title: groupTitle(param),
                          first: i === 0,
                          total: groups.reduce((n, g) => n + Object.keys(Object(selectedManager.args[g.param] ?? {})).length, 0),
                        }
                      : undefined
                  }
                  managerId={selectedManager.id}
                  managerClass={selectedManager.class}
                  item={item}
                  value={selectedManager.args[param]}
                  path={`${managerPath(selectedIndex, selectedManager.id)}.${param}`}
                  switcher={switcher}
                  {...(selectedInfo?.type === "observation" && {
                    sizes: observationSizes(selectedManager, param, built),
                    history: typeof selectedManager.args.history_len === "number" ? selectedManager.args.history_len : 1,
                    onCheck: runCheck,
                    checking: check === "running",
                  })}
                  episodeSec={
                    spec.env && "max_episode_length_sec" in spec.env
                      ? (spec.env.max_episode_length_sec as number | null)
                      : DEFAULT_EPISODE_SEC
                  }
                  selected={selection.item ?? null}
                  onSelect={(item) => (item ? select({ kind: "manager", id: selectedManager.id, item }) : showSettings())}
                  onChange={(next) =>
                    edit((d) => {
                      d.managers[selectedIndex].args[param] = next;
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
              objects={spec.scene.objects ?? {}}
              selection={selection}
              onSelect={select}
              highlight={highlight}
              onAddSensor={addSensor}
              onMoveSensor={(name, pos, euler) =>
                edit((d) => {
                  const sensor = d.scene.sensors![name];
                  sensor.pos_offset = pos;
                  sensor.euler_offset = euler;
                })
              }
            />
            {!sceneLayout && (
              // The whole preview is the button, so a click doesn't turn the robot instead
              <button className="mini-expand" onClick={() => setPinned(true)} title="Show the robot large" aria-label="Show the robot large" />
            )}
            {/* Posing is watched in the 3D view, so its sliders sit over it */}
            {posed && (
              <div className={`pose-float${poseOpen ? " open" : ""}`}>
                <button className="panel-title as-button" onClick={() => setPoseOpen(!poseOpen)} aria-expanded={poseOpen}>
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
          {/* Outside the view, which clips, so they can sit above the small one */}
          <div className="viewer-actions">
            {contactPage && sceneLayout && preview && <ContactLinks manager={selectedManager} links={preview.links.map((l) => l.name)} />}
            {poseTarget && (
              <button
                className="button secondary"
                disabled={!!poseTarget.unreadable || !poseTarget.joints.length || !posing.joints}
                title={poseTarget.unreadable ?? `Write the robot's current pose, as Pose sets it, into ${poseTarget.id}'s default_pos`}
                onClick={() => edit((d) => saveDefaultPose(d, poseTarget, posing.joints!))}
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
        <JsonView spec={spec} file={experiment.id.replace(/^spec:/, "")} selection={selection} dirty={dirty} onClose={() => setShowJson(false)} />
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

/**
 * The links to tint in the 3D view: those of the field pointed at, so a pattern can be checked
 * as it's written; else those the selected actuator or contact manager matches; or else every
 * contact manager's.
 */
function highlightedLinks(
  spec: SpecData,
  registry: Registry | null,
  preview: RobotPreview | null,
  selection: Selection,
  pointed: NameTarget | null,
): string[] {
  if (!preview) return [];
  const patternsIn = (value: unknown) =>
    typeof value === "string" ? [value] : Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
  const matching = (names: string[], patterns: string[]) =>
    names.filter((name) => patterns.some((pattern) => fullMatch(pattern, name)));
  const links = preview.links.map((l) => l.name);
  // A joint is shown by the link it moves
  const jointLinks = (patterns: string[]) =>
    preview.joints.filter((j) => patterns.some((p) => fullMatch(p, j.name))).map((j) => j.link);

  if (pointed) return pointed.kind === "joint" ? jointLinks(pointed.patterns) : matching(links, pointed.patterns);
  // A link or site picked to look at is shown alone, by the selection's own color
  if (onlyLookedAt(selection)) return [];

  const selected = selection?.kind === "manager" ? spec.managers.find((m) => m.id === selection.id) : undefined;
  if (selected && managerType(registry, selected) === "actuator") {
    // The selected joint, or else all it drives
    const joint = selection?.kind === "manager" ? selection.item : undefined;
    return jointLinks(joint ? [exactPattern(joint)] : patternsIn(selected.args.joint_names));
  }
  if (selected && managerType(registry, selected) === "contact") return matching(links, patternsIn(selected.args.link_names));
  return matching(
    links,
    spec.managers.filter((m) => managerType(registry, m) === "contact").flatMap((m) => patternsIn(m.args.link_names)),
  );
}

/** Each observation's size from the last build, where its function is as it was built. */
function observationSizes(manager: ManagerData, param: string, built: LastBuild | null) {
  const now = isPlainObject(manager.args[param]) ? manager.args[param] : {};
  const then = built?.spec.managers.find((m) => m.id === manager.id)?.args[param];
  const sizes = built?.result.observation_items?.[manager.id] ?? {};
  // Only the function decides the size; a scale, noise or clip leaves it as it was
  const source = (item: unknown) => (isPlainObject(item) ? JSON.stringify([item.fn, item.params]) : null);
  return Object.fromEntries(
    Object.keys(now).map((key) => {
      const same = isPlainObject(then) && source(then[key]) === source(now[key]);
      return [key, same && key in sizes ? sizes[key] : null];
    }),
  );
}

/** The usual undo arrow, curving back to the left, or mirrored for redo. */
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
