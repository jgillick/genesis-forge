// Building a spec: its managers, scene and sensors, with the robot in 3D
import { Fragment, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  api,
  CheckResult,
  Experiment,
  ManagerData,
  ParamInfo,
  Registry,
  RobotPose,
  RobotPreview,
  Schema,
  SensorData,
  SpecData,
  SpecProblem,
} from "./api";
import { actuatorManagers, defaultPose, movableJoints, saveDefaultPose } from "./pose";
import { JointSlider, PosePanel, Posing } from "./PosePanel";
import { hashParams, navigate, setHash } from "./nav";
import { RobotPicker } from "./RobotPicker";
import { CodeRequest } from "./templates";

// The editor brings CodeMirror, so it's loaded the first time it's opened
const CodeEditor = lazy(() => import("./CodeEditor"));
import { CameraPlacement, RAY_SENSORS, RobotView, ScenePart, Selection, ViewHandle } from "./RobotView";
import { FormContext, FormContextValue, NameTarget, ParamsForm, Problems, Row, ValueField } from "./SchemaForm";
import { countRefs, fullMatch, groupBy, isPlainObject, managerPath, newManagerId, refTargets, renameRefs } from "./spec";

// How long edits settle before the spec is checked again, or the robot rebuilt
const VALIDATE_DELAY_MS = 400;
const PREVIEW_DELAY_MS = 800;
// Edits closer together than this are one step to undo, so typing a number isn't a step a digit
const UNDO_GROUP_MS = 500;
const UNDO_STEPS = 200;

/**
 * Managers by what they're for, in about the order an environment is put together, with what
 * the outline calls a manager of each type when it's the only one. The first group's managers
 * go with the scene.
 */
const PURPOSES: { title: string; types: Record<string, string> }[] = [
  { title: "Robot and world", types: { terrain: "Terrain map" } },
  { title: "How it moves", types: { actuator: "Actuators", action: "Actions" } },
  { title: "What it senses", types: { observation: "Observations", command: "Commands", contact: "Contacts" } },
  { title: "What it learns from", types: { reward: "Rewards", termination: "Terminations" } },
  { title: "During episodes", types: { entity: "Resets", event: "Events" } },
  { title: "Watching", types: { monitor: "Monitors" } },
];
const purposeOf = (type: string) => {
  const i = PURPOSES.findIndex((p) => type in p.types);
  return i < 0 ? PURPOSES.length : i;
};

const SENSOR_TYPES = ["IMU", "Raycaster", "Lidar", "DepthCamera", "Contact", "ContactForce"];
const PATTERN_TYPES = ["GridPattern", "SphericalPattern", "DepthCameraPattern"];

const vector = (n: number): Schema => ({ type: "array", prefixItems: Array(n).fill({ type: "number" }) });
const any: Schema = { type: "object" };

/**
 * The parts of a scene the builder lays out itself, as params so ParamsForm can show them.
 * The robot's file and morph are picked with RobotPicker instead.
 */
const ROBOT_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3), default: [0, 0, 0] },
  quat: { required: false, schema: vector(4), default: [1, 0, 0, 0] },
  options: { required: false, schema: any, default: {} },
};
const CAMERA_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3), default: [-2, -1.5, 1.75] },
  lookat: { required: false, schema: vector(3), default: [0, 0, 0] },
  res: { required: false, schema: { type: "array", prefixItems: [{ type: "integer" }, { type: "integer" }] }, default: [1280, 720] },
  fov: { required: false, schema: { type: "number" }, default: 40 },
  follow_robot: { required: false, schema: { type: "boolean" }, default: true },
};
const ENV_PARAMS: Record<string, ParamInfo> = {
  dt: { required: false, schema: { type: "number" }, default: 0.02 },
  max_episode_length_sec: {
    required: false,
    schema: { anyOf: [{ type: "number" }, { type: "null" }], "x-none-label": "No limit" },
    default: 20,
    doc: "Leave it empty for episodes that only end on a termination.",
  },
  max_episode_random_scaling: { required: false, schema: { type: "number" }, default: 0 },
};
const TRAINING_PARAMS: Record<string, ParamInfo> = {
  num_envs: { required: false, schema: { type: "integer" }, default: 4096 },
  max_iterations: { required: false, schema: { type: "integer" }, default: 500 },
  video: {
    required: false,
    schema: {
      anyOf: [
        {
          type: "object",
          title: "recorded",
          properties: { every_n_iterations: { type: "integer" }, length_sec: { type: "number" } },
          required: ["every_n_iterations", "length_sec"],
        },
        { type: "null" },
      ],
    },
    default: { every_n_iterations: 25, length_sec: 10 },
  },
};

interface BuilderProps {
  experiment: Experiment;
  onDirtyChange: (dirty: boolean) => void;
  /** Where in the top bar to put undo, the save state and the like, while the builder shows */
  toolbar: HTMLElement | null;
}

export function Builder({ experiment, onDirtyChange, toolbar }: BuilderProps) {
  const [spec, setSpec] = useState<SpecData | null>(null);
  const [saved, setSaved] = useState("");
  const [loadError, setLoadError] = useState<string | null>(null);
  const [registry, setRegistry] = useState<Registry | null>(null);
  const [registryError, setRegistryError] = useState<string | null>(null);
  // Your own modules next to the spec, the one open in the code editor, and a count of saves
  // to them, which the catalog is read again on
  const [codeModules, setCodeModules] = useState<string[]>([]);
  const [coding, setCoding] = useState<CodeRequest | null>(null);
  const [codeSaves, setCodeSaves] = useState(0);
  const [problems, setProblems] = useState<SpecProblem[]>([]);
  const [selection, setSelection] = useState<Selection>(() => selectionFromHash() ?? { kind: "scene", part: "robot" });
  // What's open is kept in the URL, so a reload opens it again
  useEffect(() => {
    const params = hashParams();
    if (!selection) params.delete("item");
    else params.set("item", `${selection.kind}:${selection.kind === "manager" ? selection.id : selection.kind === "scene" ? selection.part : selection.name}`);
    setHash(params);
  }, [selection]);
  // Back and Forward open what the URL they went to names, while it's this spec's
  useEffect(() => {
    const onPop = () => {
      if (hashParams().get("experiment") !== experiment.id) return;
      setSelection(selectionFromHash() ?? { kind: "scene", part: "robot" });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [experiment.id]);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [check, setCheck] = useState<CheckResult | "running" | null>(null);
  const [showProblems, setShowProblems] = useState(false);
  const [preview, setPreview] = useState<RobotPreview | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  // The joint positions the robot is shown in, which start as the spec's default_pos
  const [joints, setJoints] = useState<Record<string, number> | null>(null);
  // The inspector can be closed to give the 3D view the room, and selecting something opens it
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [poseOpen, setPoseOpen] = useState(false);
  // The 3D view kept large while something that isn't in it is edited
  const [pinned, setPinned] = useState(false);
  const view = useRef<ViewHandle | null>(null);
  // The joints or links of the field being hovered, or else of the one being typed in, shown on
  // the robot in place of the selection's
  const [pointed, setPointed] = useState<{ hover: NameTarget | null; focus: NameTarget | null }>({
    hover: null,
    focus: null,
  });
  const pointAt = useCallback(
    (how: "hover" | "focus", target: NameTarget | null) => setPointed((p) => ({ ...p, [how]: target })),
    [],
  );
  // A field that's gone with the selection gets no mouseleave or blur to say so
  useEffect(() => setPointed({ hover: null, focus: null }), [selection]);

  /** Show something in the inspector, opening it if it was closed. */
  const select = useCallback((next: Selection) => {
    navigate();
    setSelection(next);
    if (next) setInspectorOpen(true);
  }, []);

  // Esc closes the inspector, unless it's ending an edit in a field
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.defaultPrevented) return;
      if ((e.target as HTMLElement | null)?.closest?.("input, select, textarea, .modal")) return;
      setInspectorOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const text =useMemo(() => (spec ? JSON.stringify(spec) : ""), [spec]);
  const dirty = Boolean(spec) && text !== saved;
  useEffect(() => onDirtyChange(dirty), [dirty, onDirtyChange]);

  // What undo and redo go back and forth through. The spec is mirrored in a ref so an edit can
  // record what it replaces without a state updater, which StrictMode runs twice.
  const specRef = useRef<SpecData | null>(null);
  const history = useRef({ past: [] as SpecData[], future: [] as SpecData[], lastEdit: 0 });
  const [steps, setSteps] = useState({ undo: 0, redo: 0 });
  const show = useCallback((next: SpecData) => {
    specRef.current = next;
    setSpec(next);
    setSteps({ undo: history.current.past.length, redo: history.current.future.length });
  }, []);

  useEffect(() => {
    api.spec(experiment.id).then(
      ({ spec }) => {
        history.current = { past: [], future: [], lastEdit: 0 };
        show(spec);
        setSaved(JSON.stringify(spec));
      },
      (e) => setLoadError(String(e.message ?? e)),
    );
  }, [experiment.id]);

  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  // The catalog depends on the spec's imports, which may add functions and managers
  const imports = JSON.stringify(spec?.imports ?? []);
  useEffect(() => {
    if (!spec) return;
    api.registry(experiment.id, JSON.parse(imports)).then(
      (r) => {
        setRegistry(r);
        setRegistryError(null);
      },
      (e) => setRegistryError(String(e.message ?? e)),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [experiment.id, imports, codeSaves, Boolean(spec)]);

  useEffect(() => {
    api.codeModules(experiment.id).then((r) => setCodeModules(r.modules), () => undefined);
  }, [experiment.id, codeSaves]);

  useEffect(() => {
    if (!spec) return;
    const timer = setTimeout(() => {
      api.validateSpec(experiment.id, spec).then((r) => setProblems(r.errors), () => undefined);
    }, VALIDATE_DELAY_MS);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text]);

  // The robot is rebuilt by Genesis only when its own section changes
  const robotText = JSON.stringify(spec?.scene.robot ?? null);
  useEffect(() => {
    if (!spec) return;
    let current = true;
    setPreviewLoading(true);
    const timer = setTimeout(() => {
      api.robotPreview(experiment.id, spec.scene.robot).then(
        (p) => {
          if (!current) return;
          setPreview(p);
          setPreviewError(null);
          setPreviewLoading(false);
        },
        (e) => {
          if (!current) return;
          setPreviewError(String(e.message ?? e));
          setPreviewLoading(false);
        },
      );
    }, PREVIEW_DELAY_MS);
    return () => {
      current = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robotText, experiment.id]);

  // The robot stands in the spec's default_pos, and moves to it again whenever that changes.
  // Other edits leave alone the joints someone is posing.
  const stance = useMemo(
    () => (spec && preview ? JSON.stringify(defaultPose(spec, movableJoints(preview))) : null),
    [spec, preview],
  );
  useEffect(() => {
    if (stance) setJoints(JSON.parse(stance));
  }, [stance]);

  const ready = Boolean(preview) && !previewLoading && !previewError;
  const { pose, error: poseError } = usePose(experiment.id, spec?.scene.robot, joints, ready);

  // The preview with its links where Genesis posed them, for the 3D view and the inspector
  const posed = useMemo((): RobotPreview | null => {
    if (!preview || !pose) return preview;
    const byName = new Map(pose.links.map((l) => [l.name, l]));
    return {
      ...preview,
      links: preview.links.map((l) => {
        const p = byName.get(l.name);
        return p ? { ...l, pos: p.pos, quat: p.quat } : l;
      }),
    };
  }, [preview, pose]);

  const posing: Posing = {
    joints,
    setJoint: (name, value) => setJoints((current) => ({ ...(current ?? {}), [name]: value })),
    loadDefaults: () => spec && preview && setJoints(defaultPose(spec, movableJoints(preview))),
    pose,
    error: poseError,
  };

  /** Change the spec through a copy, so React sees a new one, and so it can be undone. */
  const edit = useCallback(
    (change: (draft: SpecData) => void) => {
      const current = specRef.current;
      if (!current) return;
      const draft = structuredClone(current);
      change(draft);
      const h = history.current;
      const now = Date.now();
      if (now - h.lastEdit > UNDO_GROUP_MS) {
        h.past.push(current);
        if (h.past.length > UNDO_STEPS) h.past.shift();
      }
      h.lastEdit = now;
      h.future = [];
      show(draft);
    },
    [show],
  );

  const undo = useCallback(() => {
    const h = history.current;
    const previous = h.past.pop();
    if (!previous || !specRef.current) return;
    h.future.push(specRef.current);
    // The next edit starts a step of its own, rather than joining the one undone
    h.lastEdit = 0;
    show(previous);
  }, [show]);

  const redo = useCallback(() => {
    const h = history.current;
    const next = h.future.pop();
    if (!next || !specRef.current) return;
    h.past.push(specRef.current);
    h.lastEdit = 0;
    show(next);
  }, [show]);

  const save = useCallback(async () => {
    if (!spec) return;
    setSaving(true);
    setSaveError(null);
    try {
      const result = await api.saveSpec(experiment.id, spec);
      setSaved(JSON.stringify(spec));
      setProblems(result.errors);
      return true;
    } catch (e) {
      setSaveError(String((e as Error).message ?? e));
      return false;
    } finally {
      setSaving(false);
    }
  }, [experiment.id, spec]);

  const runCheck = async () => {
    if (dirty && !(await save())) return;
    setCheck("running");
    try {
      setCheck(await api.checkSpec(experiment.id));
    } catch (e) {
      setCheck({ ok: false, error: String((e as Error).message ?? e) });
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
        ? { joint: movableJoints(preview).map((j) => j.name), link: preview.links.map((l) => l.name) }
        : undefined,
      pointAt,
    }),
    [registry, spec, problems, codeModules, preview, pointAt],
  );

  /** A module was saved: import it if the spec doesn't yet, and read the catalog again. */
  const codeSaved = (module: string) => {
    if (!specRef.current?.imports?.includes(module)) {
      edit((d) => {
        d.imports = [...(d.imports ?? []), module];
      });
    }
    setCodeSaves((n) => n + 1);
  };

  if (loadError) return <div className="banner error">{loadError}</div>;
  if (!spec) return <p className="muted">Loading the spec…</p>;

  const sensors = spec.scene.sensors ?? {};
  const highlight = highlightedLinks(spec, registry, preview, selection, pointed.hover ?? pointed.focus);
  // The robot gets the room only while what's edited is on it; otherwise the settings do
  const sceneLayout = pinned || !inspectorOpen || onTheRobot(selection);
  // The open ActuatorManager, whose default_pos the robot's current pose can be written into
  const poseTarget =
    selection?.kind === "manager" && preview
      ? actuatorManagers(spec, movableJoints(preview)).find((a) => a.id === selection.id)
      : undefined;

  const addSensor = (link: string, type: string) => {
    let name = type.toLowerCase();
    for (let n = 2; name in sensors; n++) name = `${type.toLowerCase()}_${n}`;
    const sensor: SensorData = { type, link, pos_offset: [0, 0, 0], euler_offset: [0, 0, 0] };
    if (RAY_SENSORS.includes(type)) {
      sensor.options = {
        pattern: { type: "GridPattern", resolution: 0.1, size: [1.0, 1.0], direction: [0, 0, -1] },
        max_range: 1.0,
      };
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
                ↶
              </button>
              <button className="icon-button" onClick={redo} disabled={!steps.redo} title="Redo (⌘⇧Z)" aria-label="Redo">
                ↷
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
              <button
                className="button ghost"
                onClick={runCheck}
                disabled={check === "running"}
                title="Build the environment once, on the CPU, to find what only building it shows"
              >
                {check === "running" ? "Building…" : "Check build"}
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
            </div>,
            toolbar,
          )}

        <div className={`builder-body ${sceneLayout ? "scene" : "editor"}${inspectorOpen ? "" : " no-inspector"}`}>
          <Outline
            spec={spec}
            registry={registry}
            problems={problems}
            selection={selection}
            onSelect={select}
            onAddManager={(cls) => {
              const id = newManagerId(cls, spec.managers.map((m) => m.id));
              const args: Record<string, unknown> = {};
              edit((d) => {
                d.managers.push({ id, class: cls, args });
              });
              select({ kind: "manager", id });
            }}
          />
          <div className="viewer-host">
            <RobotView
              viewRef={view}
              preview={posed}
              loading={previewLoading}
              error={previewError}
              sensors={sensors}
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
            <aside className={`inspector${sceneLayout ? "" : " wide"}`}>
              {sceneLayout && (
                <button
                  className="icon-button inspector-close"
                  aria-label="Close the inspector"
                  title="Close (Esc)"
                  onClick={() => setInspectorOpen(false)}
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
              />
            </aside>
          )}
        </div>
      </div>
      {coding && (
        <Suspense fallback={null}>
          <CodeEditor
            experimentId={experiment.id}
            request={coding}
            spec={spec}
            joints={joints}
            onSaved={codeSaved}
            onClose={() => setCoding(null)}
          />
        </Suspense>
      )}
    </FormContext.Provider>
  );
}

/**
 * Genesis's pose of the robot with these joint positions, placed where the spec says.
 *
 * One request is in flight at a time, and the next sends whatever is newest by then, so
 * dragging a slider never queues up stale poses.
 */
function usePose(
  experimentId: string,
  robot: SpecData["scene"]["robot"] | undefined,
  joints: Record<string, number> | null,
  ready: boolean,
) {
  const [pose, setPose] = useState<RobotPose | null>(null);
  const [error, setError] = useState<string | null>(null);
  const busy = useRef(false);
  const waiting = useRef<{ robot: unknown; joints: Record<string, number> } | null>(null);

  // By its contents: every edit to the spec copies it, robot section and all
  const robotJson = JSON.stringify(robot ?? null);
  const body = useMemo(
    () => (ready && robot && joints ? { robot: JSON.parse(robotJson), joints } : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ready, robotJson, joints],
  );

  useEffect(() => {
    if (!body) return;
    const send = async (next: { robot: unknown; joints: Record<string, number> }) => {
      busy.current = true;
      try {
        setPose(await api.pose(experimentId, next.robot, next.joints));
        setError(null);
      } catch (e) {
        setError(String((e as Error).message ?? e));
      } finally {
        busy.current = false;
        const after = waiting.current;
        waiting.current = null;
        if (after) send(after);
      }
    };
    if (busy.current) waiting.current = body;
    else send(body);
  }, [body, experimentId]);

  return { pose, error };
}

/** What to show for a problem, from where the server says it is. */
function selectionFor(where: string, spec: SpecData): Selection {
  const manager = /^managers\[(\d+)\]/.exec(where);
  if (manager) {
    const m = spec.managers[Number(manager[1])];
    return m ? { kind: "manager", id: m.id } : null;
  }
  const sensor = /^scene\.sensors\.([^.]+)/.exec(where);
  if (sensor) return { kind: "sensor", name: sensor[1] };
  if (where.startsWith("scene.terrain")) return { kind: "scene", part: "terrain" };
  if (where.startsWith("scene.camera")) return { kind: "scene", part: "camera" };
  if (where.startsWith("scene.robot")) return { kind: "scene", part: "robot" };
  if (where.startsWith("training")) return { kind: "scene", part: "training" };
  if (where === "imports") return { kind: "scene", part: "imports" };
  return { kind: "scene", part: "simulation" };
}

/** Whether what's selected is on the robot or around it, and so wants the 3D view large. */
const onTheRobot = (selection: Selection) =>
  !selection ||
  selection.kind === "link" ||
  selection.kind === "sensor" ||
  (selection.kind === "scene" && ["robot", "terrain", "camera"].includes(selection.part));

/** The selection a URL's "item" names, like "manager:rewards" or "link:base". */
function selectionFromHash(): Selection | undefined {
  const item = hashParams().get("item");
  const cut = item?.indexOf(":") ?? -1;
  if (!item || cut < 0) return undefined;
  const [kind, name] = [item.slice(0, cut), item.slice(cut + 1)];
  if (kind === "manager") return { kind, id: name };
  if (kind === "link" || kind === "sensor") return { kind, name };
  if (kind === "scene") return { kind, part: name as ScenePart };
  return undefined;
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
  const typeOf = (m: ManagerData) => registry?.managers[m.class]?.type;
  const patternsIn = (value: unknown) =>
    typeof value === "string" ? [value] : Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
  const matching = (names: string[], patterns: string[]) =>
    names.filter((name) => patterns.some((pattern) => fullMatch(pattern, name)));
  const links = preview.links.map((l) => l.name);
  // A joint is shown by the link it moves
  const jointLinks = (patterns: string[]) =>
    preview.joints.filter((j) => patterns.some((p) => fullMatch(p, j.name))).map((j) => j.link);

  if (pointed) return pointed.kind === "joint" ? jointLinks(pointed.patterns) : matching(links, pointed.patterns);

  const selected = selection?.kind === "manager" ? spec.managers.find((m) => m.id === selection.id) : undefined;
  if (selected && typeOf(selected) === "actuator") return jointLinks(patternsIn(selected.args.joint_names));
  if (selected && typeOf(selected) === "contact") return matching(links, patternsIn(selected.args.link_names));
  return matching(
    links,
    spec.managers.filter((m) => typeOf(m) === "contact").flatMap((m) => patternsIn(m.args.link_names)),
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

function Outline({
  spec,
  registry,
  problems,
  selection,
  onSelect,
  onAddManager,
}: {
  spec: SpecData;
  registry: Registry | null;
  problems: SpecProblem[];
  selection: Selection;
  onSelect: (s: Selection) => void;
  onAddManager: (cls: string) => void;
}) {
  const isSelected = (s: Selection) => JSON.stringify(s) === JSON.stringify(selection);
  const item = (s: Selection, label: string, detail?: string, bad = false) => (
    <button
      key={JSON.stringify(s)}
      className={`outline-item${isSelected(s) ? " selected" : ""}`}
      onClick={() => onSelect(s)}
    >
      <span className="outline-label">{label}</span>
      {detail && <span className="outline-detail">{detail}</span>}
      {bad && <span className="dot status-failed" title="Has problems" />}
    </button>
  );
  const scenePart = (part: ScenePart, label: string, detail?: string) =>
    item({ kind: "scene", part }, label, detail, problems.some((p) => selectionFor(p.where, spec)?.kind === "scene" && JSON.stringify(selectionFor(p.where, spec)) === JSON.stringify({ kind: "scene", part })));

  const managerType = (m: ManagerData) => registry?.managers[m.class]?.type ?? "unknown";
  /** Named for what it does when it's the only one of its type, and by its id otherwise. */
  const managerItem = (m: ManagerData) => {
    const type = managerType(m);
    const plain = PURPOSES[purposeOf(type)]?.types[type];
    const alone = spec.managers.filter((other) => managerType(other) === type).length === 1;
    const path = managerPath(spec.managers.indexOf(m), m.id);
    return item(
      { kind: "manager", id: m.id },
      plain && alone ? plain : m.id,
      undefined,
      problems.some((p) => p.where.startsWith(path)),
    );
  };
  const byPurpose = groupBy(spec.managers, (m) => String(purposeOf(managerType(m))));
  const managersFor = (i: number) => (byPurpose.find(([k]) => k === String(i))?.[1] ?? []).map(managerItem);
  const addable = groupBy(Object.entries(registry?.managers ?? {}), ([, info]) => String(purposeOf(info.type))).sort(
    ([a], [b]) => Number(a) - Number(b),
  );

  return (
    <nav className="outline" aria-label="Spec">
      <div className="outline-group">
        <div className="outline-heading">{PURPOSES[0].title}</div>
        {scenePart("robot", "Robot", spec.scene.robot.file.split("/").pop())}
        {Object.entries(spec.scene.sensors ?? {}).map(([name, sensor]) =>
          item(
            { kind: "sensor", name },
            name,
            `${sensor.type} on ${sensor.link ?? "the base"}`,
            problems.some((p) => p.where.startsWith(`scene.sensors.${name}`)),
          ),
        )}
        {scenePart("terrain", "Terrain", spec.scene.terrain.type === "plane" ? "flat" : "grid")}
        {managersFor(0)}
        {scenePart("camera", "Camera", spec.scene.camera === null ? "off" : undefined)}
        {scenePart("simulation", "Simulation")}
      </div>
      {PURPOSES.map(
        ({ title }, i) =>
          i > 0 &&
          managersFor(i).length > 0 && (
            <div key={title} className="outline-group">
              <div className="outline-heading">{title}</div>
              {managersFor(i)}
            </div>
          ),
      )}
      {managersFor(PURPOSES.length).length > 0 && (
        <div className="outline-group">
          <div className="outline-heading">Other</div>
          {managersFor(PURPOSES.length)}
        </div>
      )}
      <div className="outline-group">
        <select
          className="input add-manager"
          value=""
          onChange={(e) => e.target.value && onAddManager(e.target.value)}
          disabled={!registry}
          aria-label="Add a manager"
        >
          <option value="">+ Add a manager…</option>
          {addable.map(([purpose, classes]) => (
            <optgroup key={purpose} label={PURPOSES[Number(purpose)]?.title ?? "Other"}>
              {classes.map(([name]) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </optgroup>
          ))}
        </select>
      </div>
      <div className="outline-group">
        <div className="outline-heading">Training</div>
        {scenePart("training", "Training")}
        {scenePart("imports", "Your code", spec.imports?.length ? `${spec.imports.length} module${spec.imports.length > 1 ? "s" : ""}` : undefined)}
      </div>
    </nav>
  );
}

interface InspectorProps {
  /** The 3D view's camera, for looking through the spec's and taking its place from the view */
  view: React.MutableRefObject<ViewHandle | null>;
  experimentId: string;
  spec: SpecData;
  registry: Registry | null;
  preview: RobotPreview | null;
  posing: Posing;
  selection: Selection;
  onSelect: (s: Selection) => void;
  edit: (change: (draft: SpecData) => void) => void;
  onAddSensor: (link: string, type: string) => void;
}

function Inspector(props: InspectorProps) {
  const { selection } = props;
  if (!selection) return <p className="muted inspector-empty">Pick something on the left, or a link of the robot.</p>;
  switch (selection.kind) {
    case "manager":
      return <ManagerInspector {...props} id={selection.id} />;
    case "sensor":
      return <SensorInspector {...props} name={selection.name} />;
    case "link":
      return <LinkInspector {...props} name={selection.name} />;
    case "scene":
      return <SceneInspector {...props} part={selection.part} />;
  }
}

function ManagerInspector({ spec, registry, edit, onSelect, id }: InspectorProps & { id: string }) {
  const index = spec.managers.findIndex((m) => m.id === id);
  const manager = spec.managers[index];
  if (!manager) return <p className="muted inspector-empty">There's no manager '{id}' any more.</p>;
  const info = registry?.managers[manager.class];
  const path = managerPath(index, manager.id);
  const references = spec.managers.reduce((n, m) => n + (m.id === id ? 0 : countRefs(m.args, id)), 0);

  const rename = (to: string) => {
    if (!to || to === id || spec.managers.some((m) => m.id === to)) return;
    edit((d) => {
      d.managers = renameRefs(d.managers, id, to);
      d.managers[index].id = to;
    });
    onSelect({ kind: "manager", id: to });
  };
  const remove = () => {
    if (references && !confirm(`${references} argument${references > 1 ? "s" : ""} of other managers point to '${id}', and will be left pointing at nothing. Remove it anyway?`)) return;
    edit((d) => {
      d.managers.splice(index, 1);
    });
    onSelect(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">{manager.class}</span>
        <h2>{manager.id}</h2>
        {info?.doc && <p className="doc">{info.doc}</p>}
      </header>
      <Row label="id" hint="What other managers' $refs call it">
        <RenameInput value={manager.id} onRename={rename} />
        {references > 0 && <span className="muted small">{references} reference{references > 1 ? "s" : ""}</span>}
      </Row>
      <Problems path={path} />
      {info ? (
        <ParamsForm
          params={info.params}
          args={manager.args}
          path={path}
          // An observation manager is a group of observations, and some settings are the group's
          restTitle={manager.class === "ObservationManager" ? "Group settings" : undefined}
          onChange={(args) =>
            edit((d) => {
              d.managers[index].args = args;
            })
          }
        />
      ) : registry ? (
        <p className="bad">'{manager.class}' isn't a manager the catalog knows. Add its module to Imports.</p>
      ) : (
        <p className="muted">Reading the catalog…</p>
      )}
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {manager.id}
        </button>
      </div>
    </div>
  );
}

function SensorInspector({ spec, preview, edit, onSelect, name }: InspectorProps & { name: string }) {
  const sensor = spec.scene.sensors?.[name];
  if (!sensor) return <p className="muted inspector-empty">There's no sensor '{name}' any more.</p>;
  const path = `scene.sensors.${name}`;
  const set = (change: (s: SensorData) => void) =>
    edit((d) => {
      change(d.scene.sensors![name]);
    });
  const options = sensor.options ?? {};
  const pattern = isPlainObject(options.pattern) ? options.pattern : null;
  const { pattern: _, ...otherOptions } = options;
  const refs = spec.managers.reduce((n, m) => n + countRefs(m.args, `sensors.${name}`), 0);

  const rename = (to: string) => {
    if (!to || to === name || to in (spec.scene.sensors ?? {})) return;
    edit((d) => {
      d.scene.sensors = Object.fromEntries(Object.entries(d.scene.sensors ?? {}).map(([k, v]) => [k === name ? to : k, v]));
      d.managers = renameRefs(d.managers, `sensors.${name}`, `sensors.${to}`);
    });
    onSelect({ kind: "sensor", name: to });
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">sensor</span>
        <h2>{name}</h2>
        <p className="doc">
          A <span className="mono">gs.sensors.{sensor.type}</span>. Drag it in the 3D view, or set its offset from the link here. Angles are in degrees.
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as sensors.${name}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <Row label="type">
        <select className="input" value={sensor.type} onChange={(e) => set((s) => void (s.type = e.target.value))}>
          {[...new Set([...SENSOR_TYPES, sensor.type])].map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
      </Row>
      <Row label="link">
        <select className="input" value={sensor.link ?? ""} onChange={(e) => set((s) => void (s.link = e.target.value || null))}>
          <option value="">the first link</option>
          {(preview?.links ?? []).map((l) => (
            <option key={l.name}>{l.name}</option>
          ))}
          {sensor.link && !preview?.links.some((l) => l.name === sensor.link) && <option>{sensor.link}</option>}
        </select>
        <Problems path={`${path}.link`} />
      </Row>
      <Row label="pos_offset" hint="Metres, in the link's frame">
        <ValueField schema={vector(3)} value={sensor.pos_offset ?? [0, 0, 0]} onChange={(v) => set((s) => void (s.pos_offset = v as number[]))} path={`${path}.pos_offset`} />
      </Row>
      <Row label="euler_offset" hint="Degrees: roll, pitch, yaw">
        <ValueField schema={vector(3)} value={sensor.euler_offset ?? [0, 0, 0]} onChange={(v) => set((s) => void (s.euler_offset = v as number[]))} path={`${path}.euler_offset`} />
      </Row>
      {RAY_SENSORS.includes(sensor.type) && (
        <>
          <h4>Pattern</h4>
          <Row label="type">
            <select
              className="input"
              value={String(pattern?.type ?? "")}
              onChange={(e) => set((s) => void (s.options = { ...(s.options ?? {}), pattern: { type: e.target.value } }))}
            >
              {!pattern && <option value="">Pick one…</option>}
              {PATTERN_TYPES.map((t) => (
                <option key={t}>{t}</option>
              ))}
            </select>
          </Row>
          {pattern && (
            <ValueField
              schema={{ type: "object" }}
              value={Object.fromEntries(Object.entries(pattern).filter(([k]) => k !== "type"))}
              onChange={(v) => set((s) => void (s.options = { ...(s.options ?? {}), pattern: { type: pattern.type, ...(v as object) } }))}
              path={`${path}.options.pattern`}
            />
          )}
        </>
      )}
      <h4>Options</h4>
      <p className="doc">
        Other <span className="mono">gs.sensors.{sensor.type}</span> options, like <span className="mono">max_range</span> or{" "}
        <span className="mono">noise</span>.
      </p>
      <ValueField
        schema={{ type: "object" }}
        value={otherOptions}
        onChange={(v) => set((s) => void (s.options = pattern ? { ...(v as object), pattern } : (v as Record<string, unknown>)))}
        path={`${path}.options`}
      />
      <div className="inspector-foot">
        <button
          className="button danger"
          onClick={() => {
            if (refs && !confirm(`${refs} argument${refs > 1 ? "s" : ""} point to this sensor. Remove it anyway?`)) return;
            edit((d) => {
              delete d.scene.sensors![name];
            });
            onSelect(null);
          }}
        >
          Remove {name}
        </button>
      </div>
    </div>
  );
}

function LinkInspector({ spec, preview, posing, onSelect, onAddSensor, name }: InspectorProps & { name: string }) {
  const link = preview?.links.find((l) => l.name === name);
  if (!link || !preview) return <p className="muted inspector-empty">Loading the robot…</p>;
  const parent = preview.links.find((l) => l.index === link.parent);
  const joints = preview.joints.filter((j) => j.link === name);
  const movable = movableJoints(preview).filter((j) => j.link === name);
  const children = preview.links.filter((l) => l.parent === link.index);
  const sensors = Object.entries(spec.scene.sensors ?? {}).filter(([, s]) => s.link === name);
  const fmt = (v: number | null) => (v === null ? "∞" : v.toFixed(3));

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">link</span>
        <h2>{name}</h2>
      </header>
      <Row label="parent">
        {parent ? (
          <button className="linkish" onClick={() => onSelect({ kind: "link", name: parent.name })}>
            {parent.name}
          </button>
        ) : (
          <span className="muted">the root</span>
        )}
      </Row>
      {children.length > 0 && (
        <Row label="children">
          {children.map((c) => (
            <button key={c.name} className="linkish" onClick={() => onSelect({ kind: "link", name: c.name })}>
              {c.name}
            </button>
          ))}
        </Row>
      )}
      <Row label="position">
        <span className="mono">{link.pos.map((v) => v.toFixed(3)).join(", ")}</span>
      </Row>
      {joints.map((j) => (
        <Row key={j.name} label="joint">
          <span className="mono">{j.name}</span>{" "}
          <span className="muted">
            {j.type}, dof {j.dofs.join(", ")}
            {j.limits.length === 1 && ` · ${fmt(j.limits[0][0])} to ${fmt(j.limits[0][1])}`}
          </span>
        </Row>
      ))}
      {movable.length > 0 && (
        <>
          <h4>Pose</h4>
          <div className="joint-sliders">
            {movable.map((j) => (
              <JointSlider key={j.name} joint={j} posing={posing} />
            ))}
          </div>
          <p className="muted small">Save the whole pose from Pose, over the 3D view.</p>
        </>
      )}
      <h4>Sensors</h4>
      {sensors.map(([sensorName, s]) => (
        <button key={sensorName} className="linkish block" onClick={() => onSelect({ kind: "sensor", name: sensorName })}>
          {sensorName} <span className="muted">{s.type}</span>
        </button>
      ))}
      <div className="sensor-adds">
        {SENSOR_TYPES.slice(0, 3).map((type) => (
          <button key={type} className="button secondary" onClick={() => onAddSensor(name, type)}>
            + {type}
          </button>
        ))}
      </div>
    </div>
  );
}

function SceneInspector({ experimentId, spec, registry, edit, part, view }: InspectorProps & { part: ScenePart }) {
  switch (part) {
    case "robot": {
      // The picker sets these, so the form leaves them out rather than listing them as extra
      const { file, morph, ...placement } = spec.scene.robot;
      return (
        <InspectorSection title="Robot" doc="One of Genesis's own robots, or your own URDF or MJCF file.">
          <RobotPicker
            experimentId={experimentId}
            robot={spec.scene.robot}
            onPick={(robot) =>
              edit((d) => {
                d.scene.robot = robot;
              })
            }
          />
          <ParamsForm
            params={ROBOT_PARAMS}
            args={placement}
            path="scene.robot"
            onChange={(args) =>
              edit((d) => {
                d.scene.robot = { file, morph, ...args };
              })
            }
          />
          <p className="doc">Pose its joints, and stand it on the ground, from Pose at the bottom left of the 3D view.</p>
        </InspectorSection>
      );
    }
    case "terrain":
      return <TerrainInspector spec={spec} registry={registry} edit={edit} />;
    case "camera":
      return (
        <InspectorSection title="Camera" doc="Records the training videos. With it off, no videos are recorded.">
          <label className="toggle">
            <input
              type="checkbox"
              checked={spec.scene.camera !== null}
              onChange={(e) =>
                edit((d) => {
                  d.scene.camera = e.target.checked ? {} : null;
                })
              }
            />
            Record videos
          </label>
          {spec.scene.camera !== null && (
            <div className="row-actions">
              <button
                className="button secondary"
                title="Move the 3D view to where this camera is, framing what it records"
                onClick={() => {
                  const defaults = Object.fromEntries(Object.entries(CAMERA_PARAMS).map(([k, p]) => [k, p.default]));
                  const camera = { ...defaults, ...spec.scene.camera } as unknown as CameraPlacement;
                  view.current?.lookThrough(camera);
                }}
              >
                Look through it
              </button>
              <button
                className="button secondary"
                title="Put the camera where the 3D view is, looking at what it looks at"
                onClick={() => {
                  const current = view.current?.current();
                  if (!current) return;
                  const round = (v: number[]) => v.map((x) => Number(x.toFixed(3)));
                  edit((d) => {
                    d.scene.camera = { ...d.scene.camera, pos: round(current.pos), lookat: round(current.lookat) };
                  });
                }}
              >
                Use current view
              </button>
            </div>
          )}
          {spec.scene.camera !== null && (
            <ParamsForm
              params={CAMERA_PARAMS}
              args={spec.scene.camera ?? {}}
              path="scene.camera"
              onChange={(camera) =>
                edit((d) => {
                  d.scene.camera = camera;
                })
              }
            />
          )}
        </InspectorSection>
      );
    case "simulation":
      return (
        <InspectorSection title="Simulation" doc="The environment's timing, and Genesis's own simulator and rigid solver options.">
          <h4>Environment</h4>
          <ParamsForm
            params={ENV_PARAMS}
            args={spec.env ?? {}}
            path="env"
            onChange={(env) =>
              edit((d) => {
                d.env = env;
              })
            }
          />
          {(
            [
              ["sim", "Simulator", "How Genesis steps the world: substeps, gravity and the floor."],
              ["rigid", "Rigid solver", "How Genesis solves collisions, contacts and joint limits."],
            ] as const
          ).map(([key, title, doc]) => {
            const options = registry?.options?.[key];
            const set = (value: Record<string, unknown>) => edit((d) => void (d.scene[key] = value));
            return (
              <Fragment key={key}>
                <h4 title={`gs.options.${key === "sim" ? "SimOptions" : "RigidOptions"}`}>{title}</h4>
                <p className="doc">{doc}</p>
                {options ? (
                  <ParamsForm params={options.params} args={spec.scene[key] ?? {}} path={`scene.${key}`} onChange={set} />
                ) : (
                  // An older genesis-forge doesn't describe them, so they're keys and values
                  <ValueField
                    schema={{ type: "object" }}
                    value={spec.scene[key] ?? {}}
                    onChange={(v) => set(v as Record<string, unknown>)}
                    path={`scene.${key}`}
                  />
                )}
              </Fragment>
            );
          })}
        </InspectorSection>
      );
    case "training":
      return <TrainingInspector spec={spec} edit={edit} />;
    case "imports":
      return (
        <InspectorSection title="Imports" doc="Your own modules of MDP functions and managers. They're imported before the spec is read, so what's in them can be picked here by its full dotted path.">
          <ValueField
            schema={{ type: "array", items: { type: "string" } }}
            value={spec.imports ?? []}
            onChange={(imports) => edit((d) => void (d.imports = imports as string[]))}
            path="imports"
          />
          <Problems path="imports" />
        </InspectorSection>
      );
  }
}

function InspectorSection({ title, doc, children }: { title: string; doc?: string; children: React.ReactNode }) {
  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">scene</span>
        <h2>{title}</h2>
        {doc && <p className="doc">{doc}</p>}
      </header>
      {children}
    </div>
  );
}

function TerrainInspector({ spec, registry, edit }: { spec: SpecData; registry: Registry | null; edit: InspectorProps["edit"] }) {
  const terrain = spec.scene.terrain;
  const grid = terrain.grid ?? [];
  const [cell, setCell] = useState<[number, number]>([0, 0]);
  const selected = grid[cell[0]]?.[cell[1]];
  const subterrains = Object.keys(registry?.subterrains ?? {});
  const setGrid = (change: (g: Record<string, unknown>[][]) => void) =>
    edit((d) => {
      change(d.scene.terrain.grid!);
    });

  return (
    <InspectorSection title="Terrain" doc="A flat plane, or a grid of subterrains laid out by TerrainLayout.">
      <Row label="type">
        <select
          className="input"
          value={terrain.type}
          onChange={(e) =>
            edit((d) => {
              d.scene.terrain = e.target.value === "layout" ? { type: "layout", grid: [[{ type: "Flat" }]] } : { type: "plane" };
            })
          }
        >
          <option value="plane">plane</option>
          <option value="layout">layout</option>
        </select>
      </Row>
      {terrain.type === "layout" && (
        <>
          <h4>Grid</h4>
          <div className="terrain-grid" style={{ gridTemplateColumns: `repeat(${Math.max(...grid.map((r) => r.length), 1)}, 1fr) auto` }}>
            {grid.map((row, x) => (
              <div key={x} className="terrain-row" style={{ display: "contents" }}>
                {row.map((c, y) => (
                  <button
                    key={y}
                    className={`terrain-cell${cell[0] === x && cell[1] === y ? " selected" : ""}`}
                    onClick={() => setCell([x, y])}
                    title={`grid[${x}][${y}]`}
                  >
                    {String(c.type)}
                  </button>
                ))}
                <button className="icon-button" title="Add a cell to this row" onClick={() => setGrid((g) => void g[x].push({ type: "Flat" }))}>
                  +
                </button>
              </div>
            ))}
          </div>
          <div className="row-actions">
            <button className="add-button" onClick={() => setGrid((g) => void g.push([{ type: "Flat" }]))}>
              + Add a row
            </button>
            {selected && grid.flat().length > 1 && (
              <button
                className="add-button"
                onClick={() => {
                  setGrid((g) => {
                    g[cell[0]].splice(cell[1], 1);
                    if (!g[cell[0]].length) g.splice(cell[0], 1);
                  });
                  setCell([0, 0]);
                }}
              >
                Remove grid[{cell[0]}][{cell[1]}]
              </button>
            )}
          </div>
          {selected && (
            <>
              <h4>
                grid[{cell[0]}][{cell[1]}]
              </h4>
              <Row label="type">
                <select className="input" value={String(selected.type)} onChange={(e) => setGrid((g) => void (g[cell[0]][cell[1]] = { type: e.target.value }))}>
                  {subterrains.map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </select>
              </Row>
              {registry?.subterrains[String(selected.type)] && (
                <ParamsForm
                  params={registry.subterrains[String(selected.type)].params}
                  args={Object.fromEntries(Object.entries(selected).filter(([k]) => k !== "type"))}
                  path={`scene.terrain.grid[${cell[0]}][${cell[1]}]`}
                  onChange={(args) => setGrid((g) => void (g[cell[0]][cell[1]] = { type: selected.type, ...args }))}
                />
              )}
            </>
          )}
          <h4>TerrainLayout options</h4>
          <ValueField
            schema={{ type: "object" }}
            value={terrain.options ?? {}}
            onChange={(options) => edit((d) => void (d.scene.terrain.options = options as Record<string, unknown>))}
            path="scene.terrain.options"
          />
        </>
      )}
    </InspectorSection>
  );
}

function TrainingInspector({ spec, edit }: { spec: SpecData; edit: InspectorProps["edit"] }) {
  const training = spec.training ?? {};
  const { cfg, ...rest } = training;
  const shown = JSON.stringify(cfg ?? {}, null, 2);
  const [draft, setDraft] = useState(shown);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setDraft(shown), [shown]);

  return (
    <InspectorSection title="Training" doc="How the studio trains it, with rsl_rl's OnPolicyRunner. The launch form can change the number of environments and iterations for one run.">
      <ParamsForm
        params={TRAINING_PARAMS}
        args={rest}
        path="training"
        onChange={(next) =>
          edit((d) => {
            d.training = cfg === undefined ? next : { ...next, cfg };
          })
        }
      />
      <h4>Runner config</h4>
      <textarea
        className="input mono cfg"
        spellCheck={false}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          try {
            const parsed = JSON.parse(draft);
            setError(null);
            edit((d) => void (d.training = { ...(d.training ?? {}), cfg: parsed }));
          } catch (e) {
            setError(String((e as Error).message));
          }
        }}
      />
      {error && <p className="bad small">Not saved, it isn't JSON: {error}</p>}
    </InspectorSection>
  );
}

/** A name that changes when the field is left, so references are renamed once. */
function RenameInput({ value, onRename }: { value: string; onRename: (to: string) => void }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  return (
    <input
      className="input mono"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => {
        const to = draft.trim();
        if (to && to !== value) onRename(to);
        else setDraft(value);
      }}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}
