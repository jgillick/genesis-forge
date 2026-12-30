// Requests to the studio's server, and the types of what it sends
import type {
  AppStatus,
  CheckResult,
  CodeSave,
  DeployContents,
  Deployed,
  Example,
  Experiment,
  ExportResult,
  Folder,
  FolderListing,
  PreviewStage,
  Rays,
  Registry,
  RobotChoices,
  RobotFormat,
  RobotPose,
  RobotPreview,
  Run,
  SavedSpec,
  Scalars,
  SpecData,
  SpecProblem,
  TagGroup,
  TrainedWith,
  TryResult,
  Video,
  WorkspaceInfo,
} from "./apiTypes";
import { isPlainObject } from "./json";

export * from "./apiTypes";

export const isActive = (run: Run) => run.status === "queued" || run.status === "running";

/** One of the server's times, which are in epoch seconds, as a Date. */
export const fromEpochSeconds = (seconds: number) => new Date(seconds * 1000);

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

// How long a closing page waits for a server that's stuck
export const CLOSE_TIMEOUT_MS = 2000;

const pagePath = (pageId: string) => `/api/app/pages/${pageId}`;

export const api = {
  /** Tell the server that this page is open. Without this, it counts the page as gone. */
  checkIn: (pageId: string, unsavedEdits: boolean, watching: string | null, signal?: AbortSignal) =>
    request<AppStatus>(pagePath(pageId), { ...json("POST", { unsaved_edits: unsavedEdits, watching }), signal }),

  /** Tell the server that this page is closing. A beacon is sent even though the page is going away. */
  sayClosed: (pageId: string, warned: boolean) => {
    const body = new Blob([JSON.stringify({ warned })], { type: "application/json" });
    navigator.sendBeacon(`${pagePath(pageId)}/closed`, body);
  },

  /** The same, for a page that closes once the server knows. */
  sayClosedAndWait: (pageId: string) =>
    request<object>(`${pagePath(pageId)}/closed`, {
      ...json("POST", { warned: false }),
      signal: AbortSignal.timeout(CLOSE_TIMEOUT_MS),
    }),

  /** Turn the alerts about runs that finish or fail on or off. */
  setAlerts: (on: boolean) => request<object>("/api/app/alerts", json("PUT", { on })),

  /** Quit the studio, which stops the run that's training. */
  quit: () => request<object>("/api/app/quit", { method: "POST" }),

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

  resumeRun: (runId: string) => request<Run>(`${runPath(runId)}/resume`, { method: "POST" }),

  /** Export a checkpoint for a robot. It takes up to a minute. */
  deployRun: (runId: string, checkpoint: string, contents: DeployContents) =>
    request<Deployed>(`${runPath(runId)}/deploy`, json("POST", { checkpoint, contents })),

  /** Where to download what `deployRun` made. */
  deployedFileUrl: (runId: string, checkpoint: string, file: string) =>
    `${runPath(runId)}/deploy/${encodeURIComponent(checkpoint)}/${encodeURIComponent(file)}`,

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

  /** Move a spec's file to the trash, and what its runs saved if asked. Fails with a 409 while it's training. */
  deleteSpec: (experimentId: string, withRuns: boolean) =>
    request<{ path: string }>(`/api/spec${specQuery(experimentId)}&with_runs=${withRuns}`, { method: "DELETE" }),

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

  /** Pose the robot. The server saves the starting pose, to show it right away the next time. */
  pose: (experimentId: string, robot: unknown, joints: Record<string, number>, isStartingPose: boolean) =>
    request<RobotPose>(
      "/api/preview/pose",
      json("POST", { experiment_id: experimentId, robot, joints, is_starting_pose: isStartingPose }),
    ),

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
