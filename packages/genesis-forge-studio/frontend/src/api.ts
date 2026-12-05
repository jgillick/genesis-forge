// The studio API, as served by genesis_forge_studio/server.py

export type ExperimentKind = "code" | "spec";

export interface Experiment {
  id: string;
  kind: ExperimentKind;
  name: string;
  path: string;
  unsupported: string | null;
  defaults: { num_envs?: number; max_iterations?: number };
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
export type Scalars = Record<string, [number, number][]>;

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
}

export interface ClassInfo {
  doc: string;
  params: Record<string, ParamInfo>;
}

export interface ManagerInfo extends ClassInfo {
  type: string;
  /** The class and its bases, which an argument's x-ref may name */
  kinds: string[];
}

export interface FunctionInfo extends ClassInfo {
  category: string;
}

export interface Registry {
  managers: Record<string, ManagerInfo>;
  functions: Record<string, FunctionInfo>;
  values: Record<string, ClassInfo>;
  subterrains: Record<string, ClassInfo>;
  /** Genesis's own option classes, by the scene key that holds them: "sim" and "rigid" */
  options?: Record<string, ClassInfo>;
}

/** A problem with a spec, at a path like "managers[2] (actions).actuator_manager" */
export interface SpecProblem {
  message: string;
  where: string;
}

export interface CheckResult {
  ok: boolean;
  error?: string;
  where?: string;
  output?: string;
  actions?: number;
  observations?: Record<string, number>;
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

export interface RobotPreview {
  key: string;
  links: RobotLink[];
  joints: RobotJoint[];
  n_dofs: number;
}

/** Where Genesis puts every link with the robot's base placed and its joints set. */
export interface RobotPose {
  links: { name: string; pos: [number, number, number]; quat: [number, number, number, number] }[];
  /** The bottom of the robot's collision shapes, or null if it has none */
  lowest: number | null;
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

/** An error in your code, and the line it's on when it's on one of yours. */
export interface CodeProblem {
  message: string;
  line: number | null;
}

/** A saved module: the error importing it raised, or the functions in it, by category. */
export interface CodeSave {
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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      // Not JSON; the status line will do
    }
    throw new Error(message);
  }
  return response.json() as Promise<T>;
}

const runPath = (runId: string) => `/api/runs/${encodeURIComponent(runId)}`;

export const api = {
  experiments: () => request<{ workspace: string; experiments: Experiment[] }>("/api/experiments"),

  runs: (experimentId?: string) =>
    request<Run[]>(`/api/runs${experimentId ? `?experiment=${encodeURIComponent(experimentId)}` : ""}`),

  startRun: (body: { experiment_id: string; num_envs: number; max_iterations: number; device: string }) =>
    request<Run>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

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

  spec: (experimentId: string) =>
    request<{ path: string; spec: SpecData }>(`/api/spec${specQuery(experimentId)}`),

  saveSpec: (experimentId: string, spec: SpecData) =>
    request<{ errors: SpecProblem[] }>(`/api/spec${specQuery(experimentId)}`, json("PUT", spec)),

  validateSpec: (experimentId: string, spec: SpecData) =>
    request<{ errors: SpecProblem[] }>(`/api/spec/validate${specQuery(experimentId)}`, json("POST", spec)),

  checkSpec: (experimentId: string) =>
    request<CheckResult>(`/api/spec/check${specQuery(experimentId)}`, { method: "POST" }),

  newSpec: (name: string, copyFrom?: string) =>
    request<Experiment>("/api/specs", json("POST", { name, copy_from: copyFrom ?? null })),

  robotPreview: (experimentId: string, robot: unknown) =>
    request<RobotPreview>("/api/preview/robot", json("POST", { experiment_id: experimentId, robot })),

  robotGlbUrl: (key: string) => `/api/preview/robot/${key}.glb`,

  robots: (experimentId: string) =>
    request<{ built_in: RobotChoice[]; workspace: RobotChoice[] }>(`/api/robots${specQuery(experimentId)}`),

  folder: (experimentId: string, path?: string) =>
    request<Folder>(`/api/files${specQuery(experimentId)}${path ? `&path=${encodeURIComponent(path)}` : ""}`),

  pose: (experimentId: string, robot: unknown, joints: Record<string, number>) =>
    request<RobotPose>("/api/preview/pose", json("POST", { experiment_id: experimentId, robot, joints })),

  codeModules: (experimentId: string) => request<{ modules: string[] }>(`/api/code${specQuery(experimentId)}`),

  code: (experimentId: string, module: string) =>
    request<{ module: string; source: string | null }>(
      `/api/code/${encodeURIComponent(module)}${specQuery(experimentId)}`,
    ),

  saveCode: (experimentId: string, module: string, source: string) =>
    request<CodeSave>(`/api/code/${encodeURIComponent(module)}${specQuery(experimentId)}`, json("PUT", { source })),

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
    camera?: Record<string, unknown> | null;
  };
  managers: ManagerData[];
  training?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface SensorData {
  type: string;
  link?: string | null;
  pos_offset?: number[];
  euler_offset?: number[];
  options?: Record<string, unknown>;
}

export interface ManagerData {
  id: string;
  class: string;
  args: Record<string, unknown>;
}
