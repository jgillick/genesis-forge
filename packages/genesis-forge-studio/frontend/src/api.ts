// The studio API, as served by the routers in genesis_forge_studio/routes/

import { isPlainObject } from "./spec";

export type ExperimentKind = "code" | "spec";
export type RobotFormat = "URDF" | "MJCF";
/** x, y, z. Positions are in metres. */
export type Vector3 = [number, number, number];
/** w, x, y, z */
export type Quaternion = [number, number, number, number];

/** What a run trained with, read from its log directory */
export interface TrainedWith {
  log_dir: string;
  /** The spec, which a spec run copies into its log directory when it starts */
  spec: SpecData | null;
  seed: number | null;
  /** The git repositories rsl_rl recorded. `changed` lists the files changed or added since the commit. */
  git: { name: string; commit: string | null; branch: string | null; changed: string[] }[];
  checkpoints: { iteration: number; file: string }[];
}

export interface Experiment {
  id: string;
  kind: ExperimentKind;
  name: string;
  path: string;
  /** Why the studio can't train it, or null if it can */
  unsupported: string | null;
  defaults: { num_envs?: number; max_iterations?: number };
}

/** A spec that comes with the studio, to start a new spec from */
export interface Example {
  id: string;
  name: string;
}

export interface WorkspaceInfo {
  /** The path of the open workspace, or null if none is open */
  workspace: string | null;
  /** Whether the workspace has Python code that the studio won't run until the user trusts it */
  needs_trust: boolean;
  /** The paths of other workspaces opened before, the latest first */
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
  /** This and the other times are in epoch seconds */
  created_at: number;
  started_at: number | null;
  ended_at: number | null;
  exit_code: number | null;
  iteration: number;
  total_iterations: number | null;
  eta: string | null;
  /** What the run is doing before its first iteration, and since when */
  stage: "loading" | "building" | "first_iteration" | null;
  stage_at: number | null;
  /** The command that trains it, as a list of arguments */
  command: string[];
}

export interface Video {
  name: string;
  /** When the video was saved, in epoch seconds */
  mtime: number;
  size: number;
}

export interface TagGroup {
  name: string;
  tags: string[];
}

/** Each tag's [step, value] points. A value is null where it was NaN or infinite. */
export type Scalars = Record<string, [number, number | null][]>;

export const isActive = (run: Run) => run.status === "queued" || run.status === "running";

/** One of the server's times, which are in epoch seconds, as a Date. */
export const fromEpochSeconds = (seconds: number) => new Date(seconds * 1000);

/** A JSON Schema fragment from the registry. The keys that start with `x-` are the studio's own. */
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
  /** Whether this key is deprecated. The form only shows it where a spec already sets it. */
  deprecated?: boolean;
  /** The value is a $ref, which may point to these classes */
  "x-ref"?: string[];
  /** The value is an MDP function of this category */
  "x-fn"?: string;
  /** The value is an object of this class */
  "x-obj"?: string;
  /** The value is a tensor */
  "x-tensor"?: boolean;
  /** The form sets this, not the server. It offers None as a choice, not only as the default. */
  /** What an empty number field means, like "No limit" */
  "x-none-label"?: string;
}

export interface ParamInfo {
  required: boolean;
  schema: Schema;
  default?: unknown;
  /** What the argument is for, from its docstring */
  doc?: string;
  /** Whether the argument is deprecated. The form only shows it where a spec already sets it. */
  deprecated?: boolean;
}

export interface ClassInfo {
  doc: string;
  /** Whether the class is deprecated. It can't be added to a spec, but a spec that has it still works. */
  deprecated?: boolean;
  params: Record<string, ParamInfo>;
}

export interface ManagerInfo extends ClassInfo {
  type: string;
  /** The names of the class and its bases, to compare with an argument's x-ref */
  kinds: string[];
}

export interface FunctionInfo extends ClassInfo {
  category: string;
  /** Topics like "posture" or "contact", from the last line of the function's docstring */
  tags?: string[];
}

export interface Registry {
  managers: Record<string, ManagerInfo>;
  functions: Record<string, FunctionInfo>;
  values: Record<string, ClassInfo>;
  subterrains: Record<string, ClassInfo>;
  /** Genesis's option classes, by the scene key that holds them: "sim" and "rigid" */
  options?: Record<string, ClassInfo>;
  /** The options for loading a robot, by its file's format: "URDF" and "MJCF" */
  morphs?: Record<string, ClassInfo>;
  /** Genesis's sensors that attach to a link, by type. Their params leave out the link and offsets. */
  sensors?: Record<string, SensorInfo>;
  /** The patterns a ray-casting sensor casts its rays in, like GridPattern */
  patterns?: Record<string, ClassInfo>;
}

export interface SensorInfo extends ClassInfo {
  /** The patterns a ray-casting sensor can use. Other sensors have none. */
  patterns?: string[];
}

/** A problem with a spec, at a path like "managers[2] (actions).actuator_manager" */
export interface SpecProblem {
  message: string;
  where: string;
}

/** A spec written out as a project of plain Python */
export interface ExportResult {
  /** The path, relative to the workspace if the folder is in it */
  folder: string;
  files: string[];
  /** The new code experiment's id, or null if the folder isn't where the studio looks for them */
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
  pos: Vector3;
  quat: Quaternion;
}

export interface RobotJoint {
  name: string;
  type: string;
  link: string;
  dofs: number[];
  /** The lowest and highest position of each dof, where null is no limit */
  limits: [number | null, number | null][];
}

/** What the server is doing to build the robot's preview, and since when, in epoch seconds */
export interface PreviewStage {
  stage: "starting" | "building" | "exporting" | "running" | null;
  stage_at: number | null;
}

/** A <site> of an MJCF robot: a named point on a link, to mount a sensor at. */
export interface RobotSite {
  name: string;
  /** The link the site is on, or null if that link has no name */
  link: string | null;
  /** In the link's frame */
  pos: Vector3;
  /** In the link's frame */
  quat: Quaternion;
  /** Why a sensor can't go on the site, or null if it can */
  problem: string | null;
}

export interface RobotPreview {
  key: string;
  links: RobotLink[];
  /** The links Genesis merged into their parents: a URDF's links on fixed joints that links_to_keep doesn't name */
  merged_links?: string[];
  joints: RobotJoint[];
  /** An MJCF robot's named sites. A URDF has none. */
  sites: RobotSite[];
  n_dofs: number;
}

/** Where Genesis puts every link, for one set of joint positions. */
export interface RobotPose {
  links: { name: string; pos: Vector3; quat: Quaternion }[];
  /** The height of the lowest point of the robot's collision shapes, or null if it has none */
  lowest: number | null;
}

/** A robot that comes with the studio. Picking it copies it into the workspace. */
export interface BundledRobot {
  id: string;
  label: string;
  kind: string;
  morph: RobotFormat;
}

export interface RobotChoices {
  built_in: RobotChoice[];
  bundled: BundledRobot[];
  workspace: RobotChoice[];
}

/** A robot model to pick. */
export interface RobotChoice {
  label: string;
  /** The path to its file, as the spec writes it */
  file: string;
  morph: RobotFormat;
  /** What sort of robot it is. Only Genesis's own robots have this. */
  kind?: string;
  /** Whether its base can't move, like an arm on a table */
  fixed?: boolean;
  /** The folder it's in. Only robots in the workspace have this. */
  where?: string;
}

export interface Folder {
  path: string;
  parent: string | null;
  home: string;
  folders: string[];
  robots: { name: string; file: string; morph: RobotFormat }[];
}

/** A spec as its file has it. `revision` identifies that version of the file. */
export interface SavedSpec {
  path: string;
  spec: SpecData;
  revision: string;
}

/** An error in the user's code. `line` is null when the error isn't on one of their lines. */
export interface CodeProblem {
  message: string;
  line: number | null;
}

/** What the server found when it saved a module and imported it. */
export interface CodeSave {
  revision: string;
  /** The error that importing it raised, or null */
  error: CodeProblem | null;
  /** Each function's category, by name */
  functions: Record<string, string>;
}

/** What happened when one of the user's functions ran on the robot in its current pose. */
export interface TryResult {
  ok: boolean;
  /** What failed: building the environment, or running the function */
  stage?: "build" | "function";
  error?: CodeProblem;
  /** What the function printed */
  printed?: string;
  shape?: number[];
  dtype?: string;
  /** What the function returned for the one environment it ran in */
  value?: unknown;
  /** Whether `value` has NaN or infinity in it. They come as the strings "NaN", "Infinity" and "-Infinity". */
  non_finite?: boolean;
  /** Where the robot ended up. Only a reset or event function has this, since they return nothing. */
  robot?: { pos: number[]; quat: number[] };
}

export interface Rays {
  starts: Vector3[];
  dirs: Vector3[];
}

// The header that says which workspace the page shows
const WORKSPACE_HEADER = "X-Studio-Workspace";

/** The options of a request that sends JSON. */
const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

const specQuery = (experimentId: string) => `?experiment=${encodeURIComponent(experimentId)}`;

/** An error reply from the server. Its status is 409 when a file has changed since it was read. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

// The workspace this page shows. Each request names it, and the server refuses the request if
// another workspace is open, because the same experiment id can be a different spec there.
let shownWorkspace: string | null = null;

export function setShownWorkspace(path: string | null) {
  shownWorkspace = path;
}

/** The message in an error reply's `detail`, or null if it has none. */
function detailMessage(detail: unknown): string | null {
  if (!detail) return null;
  if (typeof detail === "string") return detail;
  // An error reading a spec says where it is, like {"message": …, "where": "managers[0]"}
  const hasMessage = isPlainObject(detail) && typeof detail.message === "string";
  if (!hasMessage) return JSON.stringify(detail);
  return detail.where ? `${detail.where}: ${detail.message}` : String(detail.message);
}

/** Send a request and read the JSON reply. Throws an ApiError if the server refuses it. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (shownWorkspace) headers.set(WORKSPACE_HEADER, encodeURIComponent(shownWorkspace));
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const { detail } = (await response.json()) as { detail?: unknown };
      message = detailMessage(detail) ?? message;
    } catch {
      // The reply isn't JSON, so keep the status as the message
    }
    throw new ApiError(message, response.status);
  }
  return response.json() as Promise<T>;
}

/** The message to show for something caught, which may not be an Error. */
export const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

const runPath = (runId: string) => `/api/runs/${encodeURIComponent(runId)}`;

export const api = {
  experiments: () => request<{ workspace: string; experiments: Experiment[]; examples: Example[] }>("/api/experiments"),

  workspace: () => request<WorkspaceInfo>("/api/workspace"),

  openWorkspace: (path: string, create = false) =>
    request<WorkspaceInfo>("/api/workspace", json("POST", { path, create })),

  /** Let the studio run the code in the open workspace. Fails if `path` isn't the open one. */
  trustWorkspace: (path: string) => request<WorkspaceInfo>("/api/workspace/trust", json("POST", { path })),

  /** Have the server open the system's folder dialog. The path is null if the user cancels. */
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
    const query = tags?.length ? `?${tags.map((tag) => `tags=${encodeURIComponent(tag)}`).join("&")}` : "";
    return request<Scalars>(`${runPath(runId)}/scalars${query}`);
  },

  videos: (runId: string) => request<Video[]>(`${runPath(runId)}/videos`),

  videoUrl: (runId: string, name: string) => `${runPath(runId)}/videos/${encodeURIComponent(name)}`,

  eventsUrl: (runId: string) => `${runPath(runId)}/events`,

  registry: (experimentId: string, imports: string[]) => {
    const importsQuery = imports.map((module) => `&imports=${encodeURIComponent(module)}`).join("");
    return request<Registry>(`/api/registry${specQuery(experimentId)}${importsQuery}`);
  },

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

  /** Make a spec. `startFrom` is "blank", an example's id, or the id of a spec to copy. */
  newSpec: (name: string, startFrom: string) =>
    request<Experiment>("/api/specs", json("POST", { name, start_from: startFrom })),

  robotPreview: (experimentId: string, robot: unknown) =>
    request<RobotPreview>("/api/preview/robot", json("POST", { experiment_id: experimentId, robot })),

  previewStage: () => request<PreviewStage>("/api/preview/stage"),

  robotGlbUrl: (key: string) => `/api/preview/robot/${key}.glb`,

  robots: (experimentId: string) => request<RobotChoices>(`/api/robots${specQuery(experimentId)}`),

  /** Copy a bundled robot into the workspace. The reply has the file path to write in the spec. */
  addBundledRobot: (experimentId: string, robotId: string) =>
    request<{ file: string; morph: RobotFormat }>(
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

  /** Save a module over the revision it was edited from. `basedOn` is null for a new one. Fails like saveSpec. */
  saveCode: (experimentId: string, module: string, source: string, basedOn: string | null) =>
    request<CodeSave>(
      `/api/code/${encodeURIComponent(module)}${specQuery(experimentId)}`,
      json("PUT", { source, based_on: basedOn }),
    ),

  tryFunction: (experimentId: string, spec: SpecData, fn: unknown, joints: Record<string, number>) =>
    request<TryResult>("/api/code/try", json("POST", { experiment_id: experimentId, spec, fn, joints })),

  rays: (pattern: unknown) => request<Rays>("/api/preview/rays", json("POST", { pattern })),
};

/** A spec as JSON. The builder edits this directly, so it keeps any keys it doesn't know about. */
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
    /** Groups of objects, like obstacles, by name. A $ref points to one as objects.<name>. */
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
  /** The MJCF site the sensor is mounted on. The site sets its link and offsets. */
  site?: string | null;
  pos_offset?: number[];
  euler_offset?: number[];
  options?: Record<string, unknown>;
}

/** The shapes an object can be, and the sizes each needs. Keep this the same as OBJECT_SHAPES in schema.py. */
export const OBJECT_SHAPES = { Box: ["size"], Sphere: ["radius"], Cylinder: ["radius", "height"] } as const;
export type ObjectShape = keyof typeof OBJECT_SHAPES;

export interface ObjectData {
  shape: ObjectShape;
  /** A Box's length, width and height */
  size?: number[];
  /** A Sphere's or Cylinder's radius */
  radius?: number;
  /** A Cylinder's height */
  height?: number;
  count?: number;
  /**
   * Where the first object starts. The rest start in a row behind it, along x. If this isn't set,
   * the first is a metre in front of the robot, on the ground.
   */
  pos?: number[] | null;
  fixed?: boolean;
  /** RGBA colors. The objects take them in turn. */
  colors?: number[][];
}

export interface ManagerData {
  id: string;
  class: string;
  args: Record<string, unknown>;
}
