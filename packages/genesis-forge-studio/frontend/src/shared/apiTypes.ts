// What the studio's server sends and takes, as the routers in genesis_forge_studio/routes/ define it

export type ExperimentKind = "code" | "spec";
export type RobotFormat = "URDF" | "MJCF";
/** x, y, z. Positions are in metres. */
export type Vector3 = [number, number, number];
/** w, x, y, z */
export type Quaternion = [number, number, number, number];

export interface Checkpoint {
  iteration: number;
  file: string;
}

/** What to export for a robot: the bundle alone, or in a zip file with a program that runs it */
export type DeployContents = "bundle" | "starter_kit";

/** An export that's ready to download */
export interface Deployed {
  file: string;
  /** What to look out for on the robot, a sentence or two each */
  warnings: string[];
}

/** What a run trained with, read from its log directory */
export interface TrainedWith {
  log_dir: string;
  /** The spec, which a spec run copies into its log directory when it starts */
  spec: SpecData | null;
  seed: number | null;
  /** The git repositories rsl_rl recorded. `changed` lists the files changed or added since the commit. */
  git: { name: string; commit: string | null; branch: string | null; changed: string[] }[];
  /** The latest is last */
  checkpoints: Checkpoint[];
}

export interface Experiment {
  id: string;
  kind: ExperimentKind;
  name: string;
  path: string;
  /** Why the studio can't train it, or null if it can */
  unsupported: string | null;
  /** What the Train form starts with */
  defaults: { num_envs: number; max_iterations: number };
}

/** A spec that comes with the studio, to start a new spec from */
export interface Example {
  id: string;
  name: string;
  /** The spec's file */
  path: string;
}

/** What the studio is doing, as it affects quitting it */
export interface AppStatus {
  /** Whether closing this page quits the studio, and so stops the run */
  closing_stops_training: boolean;
  /** Whether another window of the studio has unsaved edits */
  others_have_edits: boolean;
  /** Whether the studio shows an alert when a run finishes or fails */
  alerts: boolean;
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
  /** How long the run wasn't training between its start and end, if it was resumed */
  idle_sec: number;
  exit_code: number | null;
  iteration: number;
  total_iterations: number | null;
  /** How long the latest iteration took, in seconds */
  iteration_sec: number | null;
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
  /** The pattern a dict's keys match. Only a dict whose keys are whole numbers has one. */
  propertyNames?: { pattern: string };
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
  /** Its methods that make a condition for an item's `when`, like the velocity command's "when_stopped" */
  conditions?: Record<string, ConditionInfo>;
}

export interface ConditionInfo {
  doc: string;
  params: Record<string, ParamInfo>;
}

export interface FunctionInfo extends ClassInfo {
  category: string;
  /** Topics like "posture" or "contact", from the last line of the function's docstring */
  tags?: string[];
  /** Its methods a $ref can point to, like terrain_level's "subterrain" */
  methods?: string[];
}

export interface Registry {
  managers: Record<string, ManagerInfo>;
  functions: Record<string, FunctionInfo>;
  values: Record<string, ClassInfo>;
  subterrains: Record<string, ClassInfo>;
  /** The options of the terrain's layout. Its params leave out the scene and the grid. */
  terrain_layout?: ClassInfo;
  /** Genesis's option classes, by the scene key that holds them: "sim" and "rigid" */
  options?: Record<string, ClassInfo>;
  /** The options for loading a robot, by its file's format: "URDF" and "MJCF" */
  morphs?: Record<string, ClassInfo>;
  /** Genesis's sensors that attach to a link, by type. Their params leave out the link and offsets. */
  sensors?: Record<string, SensorInfo>;
  /** The patterns a ray-casting sensor casts its rays in, like GridPattern */
  patterns?: Record<string, ClassInfo>;
  defaults: SpecDefaults;
  object_shapes: ShapeInfo[];
}

/** What a spec gets for the settings it leaves out, by the section they're in */
export interface SpecDefaults {
  env: Record<string, unknown>;
  robot: Record<string, unknown>;
  terrain: Record<string, unknown>;
  camera: Record<string, unknown>;
  training: Record<string, unknown>;
  object: CompleteObject;
}

/** A shape an object can be, and the sizes it takes, like a Sphere's radius */
export interface ShapeInfo {
  name: ObjectShape;
  sizes: string[];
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
  /** What a curriculum function logs after it ran, like a weight, by name */
  changed?: Record<string, number>;
}

export interface Rays {
  starts: Vector3[];
  dirs: Vector3[];
}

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

export type ObjectShape = "Box" | "Sphere" | "Cylinder";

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

/** A group of objects with every setting filled in */
export type CompleteObject = Required<ObjectData>;

export interface ManagerData {
  id: string;
  class: string;
  args: Record<string, unknown>;
}
