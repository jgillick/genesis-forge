// The studio API, as served by the routers in genesis_forge_studio/routes/

export type ExperimentKind = "code" | "spec";

/** What a run trained with, read from its log directory */
export interface TrainedWith {
  log_dir: string;
  /** The spec a spec run copied there when it started */
  spec: SpecData | null;
  seed: number | null;
  /** Each repository rsl_rl recorded: its commit, and the files changed or added since */
  git: { name: string; commit: string | null; branch: string | null; changed: string[] }[];
  checkpoints: { iteration: number; file: string }[];
}

export interface Experiment {
  id: string;
  kind: ExperimentKind;
  name: string;
  path: string;
  unsupported: string | null;
  defaults: { num_envs?: number; max_iterations?: number };
}

/** A spec a new one can start from, which comes with the studio */
export interface Example {
  id: string;
  name: string;
}

/** The workspace that's open, if one is, and the others opened before, the latest first */
export interface WorkspaceInfo {
  workspace: string | null;
  /** It has Python code that the studio won't run until you say it may */
  needs_trust: boolean;
  recent: string[];
}

/** A folder's subfolders, to pick a workspace from */
export interface FolderListing {
  path: string;
  parent: string | null;
  home: string;
  folders: string[];
}

export type RunStatus = "queued" | "running" | "completed" | "failed" | "stopped" | "interrupted";

export interface Run {
  id: string;
  experiment_id: string;
  experiment_kind: ExperimentKind;
  name: string;
  log_dir: string;
  num_envs: number;
  max_iterations: number;
  device: "gpu" | "cpu";
  status: RunStatus;
  created_at: number;
  started_at: number | null;
  ended_at: number | null;
  exit_code: number | null;
  iteration: number;
  total_iterations: number | null;
  eta: string | null;
  /** What it's doing before its first iteration, and since when */
  stage: "loading" | "building" | "first_iteration" | null;
  stage_at: number | null;
  /** What was run to train it */
  command: string[];
}

export interface Video {
  name: string;
  mtime: number;
  size: number;
}

export interface TagGroup {
  name: string;
  tags: string[];
}

/** {tag: [[step, value], ...]} */
/** Each tag's [step, value] points. A value is null where it was NaN or infinite. */
export type Scalars = Record<string, [number, number | null][]>;

export const isActive = (run: Run) => run.status === "queued" || run.status === "running";

/**
 * A JSON Schema fragment, as the registry writes them, with the studio's own keys:
 * x-ref (class names a $ref may point to), x-fn (an MDP function category), x-obj (a value
 * class) and x-tensor.
 */
export interface Schema {
  type?: "number" | "integer" | "string" | "boolean" | "array" | "object" | "null";
  title?: string;
  enum?: unknown[];
  anyOf?: Schema[];
  items?: Schema;
  prefixItems?: Schema[];
  properties?: Record<string, Schema>;
  required?: string[];
  additionalProperties?: Schema | boolean;
  description?: string;
  /** A TypedDict key on its way out, offered only where a spec already sets it */
  deprecated?: boolean;
  "x-ref"?: string[];
  "x-fn"?: string;
  "x-obj"?: string;
  "x-tensor"?: boolean;
  /** Set by the form, not the server: None is a choice of its own here, not just the default */
  "x-none"?: boolean;
  /** What an empty field means, where a number may be left out, like "No limit" */
  "x-none-label"?: string;
}

export interface ParamInfo {
  required: boolean;
  schema: Schema;
  default?: unknown;
  /** What it's for, where the code says */
  doc?: string;
  /** On its way out: offered only where a spec already sets it */
  deprecated?: boolean;
}

export interface ClassInfo {
  doc: string;
  /** On its way out: not offered for new specs, though one that has it still works */
  deprecated?: boolean;
  params: Record<string, ParamInfo>;
}

export interface ManagerInfo extends ClassInfo {
  type: string;
  /** The class and its bases, which an argument's x-ref may name */
  kinds: string[];
}

export interface FunctionInfo extends ClassInfo {
  category: string;
  /** What it's about, like "posture" or "contact", from the last line of its docstring */
  tags?: string[];
}

export interface Registry {
  managers: Record<string, ManagerInfo>;
  functions: Record<string, FunctionInfo>;
  values: Record<string, ClassInfo>;
  subterrains: Record<string, ClassInfo>;
  /** Genesis's own option classes, by the scene key that holds them: "sim" and "rigid" */
  options?: Record<string, ClassInfo>;
  /** The options of the robot's morph, by morph: "URDF" and "MJCF" */
  morphs?: Record<string, ClassInfo>;
  /** Genesis's sensors that attach to a link, by type; their link and offset are left out */
  sensors?: Record<string, SensorInfo>;
  /** The patterns a ray-casting sensor casts its rays in, like GridPattern */
  patterns?: Record<string, ClassInfo>;
}

export interface SensorInfo extends ClassInfo {
  /** The patterns it can cast its rays in, for a sensor that casts them */
  patterns?: string[];
}

/** A problem with a spec, at a path like "managers[2] (actions).actuator_manager" */
export interface SpecProblem {
  message: string;
  where: string;
}

/** A spec written out as a project of plain Python */
export interface ExportResult {
  /** Relative to the workspace, if it's in it */
  folder: string;
  files: string[];
  /** The code experiment it is, if it's somewhere the studio looks */
  experiment_id: string | null;
}

export interface CheckResult {
  ok: boolean;
  error?: string;
  where?: string;
  output?: string;
  actions?: number;
  observations?: Record<string, number>;
  /** Each observation item's size, by manager id and then item */
  observation_items?: Record<string, Record<string, number>>;
}

export interface RobotLink {
  name: string;
  index: number;
  parent: number;
  pos: [number, number, number];
  /** w, x, y, z */
  quat: [number, number, number, number];
}

export interface RobotJoint {
  name: string;
  type: string;
  link: string;
  dofs: number[];
  limits: [number | null, number | null][];
}

/** What the preview worker is doing, and since when */
export interface PreviewStage {
  stage: "starting" | "building" | "exporting" | "running" | null;
  stage_at: number | null;
}

/** A <site> of an MJCF robot: a named point on a link, to mount a sensor at. */
export interface RobotSite {
  name: string;
  /** The link it's on, or null if the model leaves that link unnamed */
  link: string | null;
  /** In the link's frame, in metres */
  pos: [number, number, number];
  /** In the link's frame: w, x, y, z */
  quat: [number, number, number, number];
  /** Why no sensor can go on it, like a link Genesis moves when it builds the scene */
  problem: string | null;
}

export interface RobotPreview {
  key: string;
  links: RobotLink[];
  /** A URDF's links on fixed joints, merged into their parents unless links_to_keep names them */
  merged_links?: string[];
  joints: RobotJoint[];
  /** An MJCF robot's named sites; a URDF has none */
  sites: RobotSite[];
  n_dofs: number;
}

/** Where Genesis puts every link with the robot's base placed and its joints set. */
export interface RobotPose {
  links: { name: string; pos: [number, number, number]; quat: [number, number, number, number] }[];
  /** The bottom of the robot's collision shapes, or null if it has none */
  lowest: number | null;
}

/** A robot that comes with the studio, which is copied into the workspace when it's picked */
export interface BundledRobot {
  id: string;
  label: string;
  kind: string;
  morph: "URDF" | "MJCF";
}

export interface RobotChoices {
  built_in: RobotChoice[];
  bundled: BundledRobot[];
  workspace: RobotChoice[];
}

/** A robot model to pick, with its file as the spec writes it. */
export interface RobotChoice {
  label: string;
  file: string;
  morph: "URDF" | "MJCF";
  /** What it is, for Genesis's own robots */
  kind?: string;
  /** Bolted to the world, like an arm on a table */
  fixed?: boolean;
  /** The folder it's in, for one in the workspace */
  where?: string;
}

export interface Folder {
  path: string;
  parent: string | null;
  home: string;
  folders: string[];
  robots: { name: string; file: string; morph: "URDF" | "MJCF" }[];
}

/** A spec as its file has it, and which version of the file that is. */
export interface SavedSpec {
  path: string;
  spec: SpecData;
  revision: string;
}

/** An error in your code, and the line it's on when it's on one of yours. */
export interface CodeProblem {
  message: string;
  line: number | null;
}

/** A saved module: the error importing it raised, or the functions in it, by category. */
export interface CodeSave {
  revision: string;
  error: CodeProblem | null;
  functions: Record<string, string>;
}

/** One of your functions, run on the robot as it's posed. */
export interface TryResult {
  ok: boolean;
  /** Where it failed: building the environment, or running the function */
  stage?: "build" | "function";
  error?: CodeProblem;
  /** What it printed */
  printed?: string;
  shape?: number[];
  dtype?: string;
  /** The value for the one env */
  value?: unknown;
  /** The value has NaN or infinity in it, which come as the strings "NaN", "Infinity" and "-Infinity" */
  non_finite?: boolean;
  /** Where the robot ended up, for a reset or an event, which act rather than return */
  robot?: { pos: number[]; quat: number[] };
}

export interface Rays {
  starts: [number, number, number][];
  dirs: [number, number, number][];
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const specQuery = (experimentId: string) => `?experiment=${encodeURIComponent(experimentId)}`;

/** A request the server refused, with its status, like 409 when a file has changed since. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

// The workspace this page shows. The server refuses requests for one it doesn't have open, since
// the same experiment id can be another spec there.
let shownWorkspace: string | null = null;

export function setShownWorkspace(path: string | null) {
  shownWorkspace = path;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (shownWorkspace) headers.set("X-Studio-Workspace", encodeURIComponent(shownWorkspace));
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const { detail } = await response.json();
      if (typeof detail === "string") {
        message = detail;
      } else if (typeof detail?.message === "string") {
        // A spec that can't be read says where, like {"message": …, "where": "managers[0]"}
        message = detail.where ? `${detail.where}: ${detail.message}` : detail.message;
      } else if (detail) {
        message = JSON.stringify(detail);
      }
    } catch {
      // Not JSON; the status line will do
    }
    throw new ApiError(message, response.status);
  }
  return response.json() as Promise<T>;
}

/** What to show for a caught error, which may not be an Error */
export const errorMessage = (e: unknown) => (e instanceof Error ? e.message : String(e));

const runPath = (runId: string) => `/api/runs/${encodeURIComponent(runId)}`;

export const api = {
  experiments: () => request<{ workspace: string; experiments: Experiment[]; examples: Example[] }>("/api/experiments"),

  workspace: () => request<WorkspaceInfo>("/api/workspace"),

  openWorkspace: (path: string, create = false) =>
    request<WorkspaceInfo>("/api/workspace", json("POST", { path, create })),

  /** Let the studio run the code in the workspace at `path`, which must be the one that's open */
  trustWorkspace: (path: string) => request<WorkspaceInfo>("/api/workspace/trust", json("POST", { path })),

  /** Ask for a folder with the system's own dialog, which the server opens. Null if cancelled. */
  chooseFolder: () => request<{ path: string | null }>("/api/workspace/choose", { method: "POST" }),

  folders: (path?: string) => request<FolderListing>(`/api/folders${path ? `?path=${encodeURIComponent(path)}` : ""}`),

  runs: (experimentId?: string) =>
    request<Run[]>(`/api/runs${experimentId ? `?experiment=${encodeURIComponent(experimentId)}` : ""}`),

  startRun: (body: { experiment_id: string; num_envs: number; max_iterations: number; device: string }) =>
    request<Run>("/api/runs", json("POST", body)),

  trainedWith: (runId: string) => request<TrainedWith>(`${runPath(runId)}/trained-with`),

  stopRun: (runId: string) => request<Run>(`${runPath(runId)}/stop`, { method: "POST" }),

  tags: (runId: string) => request<{ training: string[]; groups: TagGroup[] }>(`${runPath(runId)}/tags`),

  scalars: (runId: string, tags?: string[]) => {
    const query = tags?.length ? "?" + tags.map((t) => `tags=${encodeURIComponent(t)}`).join("&") : "";
    return request<Scalars>(`${runPath(runId)}/scalars${query}`);
  },

  videos: (runId: string) => request<Video[]>(`${runPath(runId)}/videos`),

  videoUrl: (runId: string, name: string) => `${runPath(runId)}/videos/${encodeURIComponent(name)}`,

  eventsUrl: (runId: string) => `${runPath(runId)}/events`,

  registry: (experimentId: string, imports: string[]) =>
    request<Registry>(
      `/api/registry${specQuery(experimentId)}${imports.map((m) => `&imports=${encodeURIComponent(m)}`).join("")}`,
    ),

  spec: (experimentId: string) => request<SavedSpec>(`/api/spec${specQuery(experimentId)}`),

  /** Save a spec over the revision it was edited from. Fails with a 409 if the file has changed since. */
  saveSpec: (experimentId: string, spec: SpecData, basedOn: string) =>
    request<{ errors: SpecProblem[]; revision: string }>(
      `/api/spec${specQuery(experimentId)}&based_on=${encodeURIComponent(basedOn)}`,
      json("PUT", spec),
    ),

  validateSpec: (experimentId: string, spec: SpecData) =>
    request<{ errors: SpecProblem[] }>(`/api/spec/validate${specQuery(experimentId)}`, json("POST", spec)),

  checkSpec: (experimentId: string) =>
    request<CheckResult>(`/api/spec/check${specQuery(experimentId)}`, { method: "POST" }),

  exportFolder: (experimentId: string) =>
    request<{ folder: string; exists: boolean }>(`/api/spec/export${specQuery(experimentId)}`),

  exportSpec: (experimentId: string, folder: string, overwrite: boolean) =>
    request<ExportResult>(`/api/spec/export${specQuery(experimentId)}`, json("POST", { folder, overwrite })),

  /** startFrom: "blank", an example's id, or a spec experiment's id */
  newSpec: (name: string, startFrom: string) =>
    request<Experiment>("/api/specs", json("POST", { name, start_from: startFrom })),

  robotPreview: (experimentId: string, robot: unknown) =>
    request<RobotPreview>("/api/preview/robot", json("POST", { experiment_id: experimentId, robot })),

  previewStage: () => request<PreviewStage>("/api/preview/stage"),

  robotGlbUrl: (key: string) => `/api/preview/robot/${key}.glb`,

  robots: (experimentId: string) => request<RobotChoices>(`/api/robots${specQuery(experimentId)}`),

  /** Copies a robot that comes with the studio into the workspace, and says how the spec refers to it */
  addBundledRobot: (experimentId: string, robotId: string) =>
    request<{ file: string; morph: "URDF" | "MJCF" }>(
      "/api/robots/bundled",
      json("POST", { experiment_id: experimentId, robot_id: robotId }),
    ),

  folder: (experimentId: string, path?: string) =>
    request<Folder>(`/api/files${specQuery(experimentId)}${path ? `&path=${encodeURIComponent(path)}` : ""}`),

  pose: (experimentId: string, robot: unknown, joints: Record<string, number>) =>
    request<RobotPose>("/api/preview/pose", json("POST", { experiment_id: experimentId, robot, joints })),

  codeModules: (experimentId: string) => request<{ modules: string[] }>(`/api/code${specQuery(experimentId)}`),

  code: (experimentId: string, module: string) =>
    request<{ module: string; source: string | null; revision: string | null }>(
      `/api/code/${encodeURIComponent(module)}${specQuery(experimentId)}`,
    ),

  /** Save a module over the revision it was edited from, or null for a new one. Fails with a 409 like saveSpec. */
  saveCode: (experimentId: string, module: string, source: string, basedOn: string | null) =>
    request<CodeSave>(
      `/api/code/${encodeURIComponent(module)}${specQuery(experimentId)}`,
      json("PUT", { source, based_on: basedOn }),
    ),

  tryFunction: (experimentId: string, spec: SpecData, fn: unknown, joints: Record<string, number>) =>
    request<TryResult>("/api/code/try", json("POST", { experiment_id: experimentId, spec, fn, joints })),

  rays: (pattern: unknown) => request<Rays>("/api/preview/rays", json("POST", { pattern })),
};

/**
 * A spec as JSON. The builder edits it as plain data, so whatever it doesn't know about
 * is kept as it was.
 */
export interface SpecData {
  schema_version: number;
  name: string;
  imports?: string[];
  env?: Record<string, unknown>;
  scene: {
    sim?: Record<string, unknown>;
    rigid?: Record<string, unknown>;
    terrain: { type: "plane" | "layout"; grid?: Record<string, unknown>[][]; options?: Record<string, unknown> };
    robot: {
      morph: string;
      file: string;
      pos?: number[];
      quat?: number[];
      options?: Record<string, unknown>;
    };
    sensors?: Record<string, SensorData>;
    /** Groups of objects, like obstacles, by the name a $ref uses as objects.<name> */
    objects?: Record<string, ObjectData>;
    camera?: Record<string, unknown> | null;
  };
  managers: ManagerData[];
  training?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SensorData {
  type: string;
  link?: string | null;
  /** An MJCF site it's mounted on, which gives it its link and offsets in place of its own */
  site?: string | null;
  pos_offset?: number[];
  euler_offset?: number[];
  options?: Record<string, unknown>;
}

/** The shapes an object can be, and the sizes each takes, as the server's OBJECT_SHAPES. */
export const OBJECT_SHAPES = { Box: ["size"], Sphere: ["radius"], Cylinder: ["radius", "height"] } as const;
export type ObjectShape = keyof typeof OBJECT_SHAPES;

export interface ObjectData {
  shape: ObjectShape;
  /** A Box's length, width and height */
  size?: number[];
  /** A Sphere's or Cylinder's */
  radius?: number;
  /** A Cylinder's */
  height?: number;
  count?: number;
  /** Where the first starts; the rest start in a row behind it along x. Unset is a metre in front of the robot, on the ground. */
  pos?: number[] | null;
  fixed?: boolean;
  /** RGBA, given to the objects in turn */
  colors?: number[][];
}

export interface ManagerData {
  id: string;
  class: string;
  args: Record<string, unknown>;
}
