// The scene's own settings: the robot, terrain, camera, simulation, training and imports
import { FormEvent, Fragment, MutableRefObject, useContext, useEffect, useState } from "react";
import { errorMessage, ParamInfo, Registry, Schema, SpecData } from "./api";
import { RobotPicker } from "./RobotPicker";
import { CameraPlacement, ViewHandle } from "./RobotView";
import { FormContext } from "./formContext";
import { NO_AUTOFILL, Row } from "./inputs";
import { FUNCTION_KINDS } from "./templates";
import type { Posing } from "./PosePanel";
import { ParamsForm, Problems, ValueField } from "./SchemaForm";
import type { ScenePart } from "./selection";
import { vector } from "./spec";
import type { SpecEdit } from "./useSpecHistory";

// Accepts any object. The server checks what's in it.
const any: Schema = { type: "object" };

/**
 * The parts of a scene the builder lays out itself, as params so ParamsForm can show them.
 * The robot's file and morph are picked with RobotPicker instead.
 */
const ROBOT_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3), default: [0, 0, 0] },
  quat: { required: false, schema: vector(4), default: [1, 0, 0, 0] },
};
const CAMERA_PARAMS: Record<string, ParamInfo> = {
  pos: { required: false, schema: vector(3), default: [-2, -1.5, 1.75] },
  lookat: { required: false, schema: vector(3), default: [0, 0, 0] },
  res: {
    required: false,
    schema: { type: "array", prefixItems: [{ type: "integer" }, { type: "integer" }] },
    default: [1280, 720],
  },
  fov: { required: false, schema: { type: "number" }, default: 40 },
  follow_robot: { required: false, schema: { type: "boolean" }, default: true },
};
/** How long an episode lasts when the spec doesn't say. */
export const DEFAULT_EPISODE_SEC = 20;

const ENV_PARAMS: Record<string, ParamInfo> = {
  dt: { required: false, schema: { type: "number" }, default: 0.02 },
  max_episode_length_sec: {
    required: false,
    schema: { anyOf: [{ type: "number" }, { type: "null" }], "x-none-label": "No limit" },
    default: DEFAULT_EPISODE_SEC,
    doc: "Leave it empty for episodes that only end on a termination.",
  },
  max_episode_random_scaling: { required: false, schema: { type: "number" }, default: 0 },
};
const TRAINING_PARAMS: Record<string, ParamInfo> = {
  // rsl_rl is the only runner so far. List it so the form shows it as a known setting.
  runner: {
    required: false,
    schema: { enum: ["rsl_rl"] },
    default: "rsl_rl",
    doc: "The RL library that trains it. Only rsl_rl, for now.",
  },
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

interface SceneInspectorProps {
  part: ScenePart;
  experimentId: string;
  spec: SpecData;
  registry: Registry | null;
  edit: SpecEdit;
  posing: Posing;
  /** The 3D view's camera, for looking through the spec's and taking its place from the view */
  view: MutableRefObject<ViewHandle | null>;
}

export function SceneInspector({ experimentId, spec, registry, edit, posing, part, view }: SceneInspectorProps) {
  switch (part) {
    case "robot": {
      // The picker sets these, so the form leaves them out rather than listing them as extra
      const { file, morph, options = {}, ...placement } = spec.scene.robot;
      const morphInfo = registry?.morphs?.[morph];
      const setOptions = (value: unknown) =>
        edit((d) => void (d.scene.robot.options = value as Record<string, unknown>));
      return (
        <InspectorSection title="Robot" doc="One of Genesis's own robots, or your own URDF or MJCF file.">
          <RobotPicker
            experimentId={experimentId}
            robot={spec.scene.robot}
            onPick={(robot) => {
              // Where the last robot stood is rarely right for this one
              if (robot.file !== file) posing.placeOnGround();
              edit((d) => {
                d.scene.robot = robot;
              });
            }}
          />
          <ParamsForm
            params={ROBOT_PARAMS}
            args={placement}
            path="scene.robot"
            onChange={(args) =>
              edit((d) => {
                d.scene.robot = { file, morph, options, ...args };
              })
            }
          />
          <p className="doc">
            A robot you pick is placed on the ground, posed in its default_pos. Pose its joints, and place it on the
            ground again, from Pose at the bottom left of the 3D view.
          </p>
          <h4 title={`gs.morphs.${morph}`}>{morph} options</h4>
          <p className="doc">
            How Genesis loads the file: its collision shapes, which links it merges, and the joints' armature.
          </p>
          {morphInfo ? (
            <ParamsForm params={morphInfo.params} args={options} path="scene.robot.options" onChange={setOptions} />
          ) : (
            // Without a description of the options, edit them as keys and values
            <ValueField schema={any} value={options} onChange={setOptions} path="scene.robot.options" />
          )}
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
        <InspectorSection
          title="Simulation"
          doc="The environment's timing, and Genesis's own simulator and rigid solver options."
        >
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
                  <ParamsForm
                    params={options.params}
                    args={spec.scene[key] ?? {}}
                    path={`scene.${key}`}
                    onChange={set}
                  />
                ) : (
                  // Without a description of the options, edit them as keys and values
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
      return <YourCode spec={spec} registry={registry} edit={edit} />;
  }
}

/**
 * Your own code: the modules next to the spec, which the studio writes and imports itself, and
 * modules from elsewhere, like a package of your own, which are imported by name.
 */
function YourCode({ spec, registry, edit }: { spec: SpecData; registry: Registry | null; edit: SpecEdit }) {
  const { code } = useContext(FormContext);
  const [typed, setTyped] = useState("");
  const imports = spec.imports ?? [];
  const own = code?.modules ?? [];
  const elsewhere = imports.filter((m) => !own.includes(m));
  const functionsIn = (module: string) =>
    Object.entries(registry?.functions ?? {}).filter(([name]) => name.startsWith(`${module}.`));
  // A module of one kind of function opens on that kind's help
  const kindOf = (module: string) =>
    functionsIn(module)[0]?.[1].category ??
    Object.keys(FUNCTION_KINDS).find((k) => FUNCTION_KINDS[k].module === module) ??
    "reward";

  const add = (e: FormEvent) => {
    e.preventDefault();
    const module = typed.trim();
    if (module && !imports.includes(module)) edit((d) => void (d.imports = [...imports, module]));
    setTyped("");
  };

  return (
    <InspectorSection
      title="Your code"
      doc="Rewards, observations and other functions of your own, and managers. Once a module is imported, what's in it can be picked like the built-in ones."
    >
      <h4>Next to the spec</h4>
      {own.length ? (
        <ul className="code-modules">
          {own.map((module) => {
            const functions = functionsIn(module);
            return (
              <li key={module}>
                <div className="code-module-head">
                  <span className="mono">{module}.py</span>
                  {!imports.includes(module) && (
                    <button
                      className="link"
                      title="It's not in the spec's imports, so what's in it can't be picked"
                      onClick={() => edit((d) => void (d.imports = [...imports, module]))}
                    >
                      Import it
                    </button>
                  )}
                  <button className="button ghost" onClick={() => code?.open({ module, category: kindOf(module) })}>
                    Open
                  </button>
                </div>
                <p className="muted small">
                  {functions.length
                    ? functions
                        .map(
                          ([name, info]) =>
                            `${name.slice(module.length + 1)}${info.category === "any" ? "" : ` (${info.category})`}`,
                        )
                        .join(", ")
                    : "No functions in it yet."}
                </p>
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted small">None yet. Start one with a function of its kind:</p>
      )}
      <div className="code-new">
        {Object.entries(FUNCTION_KINDS).map(([category, kind]) => (
          <button
            key={category}
            className="button secondary"
            title={`Add a ${kind.noun} to ${kind.module}.py`}
            disabled={!code}
            onClick={() => code?.open({ module: kind.module, category, create: true })}
          >
            + {kind.noun[0].toUpperCase() + kind.noun.slice(1)}
          </button>
        ))}
      </div>

      <h4>From elsewhere</h4>
      <p className="muted small">
        For code outside the spec's folder. Install its package in the Python environment the studio runs in, for
        example with <span className="mono">pip install -e path/to/your/package</span>, then add it here by its import
        name, like <span className="mono">my_robots.rewards</span>. Any custom managers in it then show up in Add a
        manager.
      </p>
      {elsewhere.length > 0 && (
        <ul className="code-modules">
          {elsewhere.map((module) => (
            <li key={module} className="code-module-head">
              <span className="mono">{module}</span>
              <button
                className="icon-button"
                aria-label={`Stop importing ${module}`}
                title="Stop importing it"
                onClick={() => edit((d) => void (d.imports = imports.filter((m) => m !== module)))}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      <form className="code-import" onSubmit={add}>
        <input
          className="input mono"
          value={typed}
          onChange={(e) => setTyped(e.target.value)}
          placeholder="my_package.rewards"
          aria-label="Module to import"
          {...NO_AUTOFILL}
        />
        <button className="button secondary" type="submit" disabled={!typed.trim()}>
          Import
        </button>
      </form>
      <Problems path="imports" />
    </InspectorSection>
  );
}

function InspectorSection({ title, doc, children }: { title: string; doc: string; children: React.ReactNode }) {
  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">scene</span>
        <h2>{title}</h2>
        <p className="doc">{doc}</p>
      </header>
      {children}
    </div>
  );
}

function TerrainInspector({ spec, registry, edit }: { spec: SpecData; registry: Registry | null; edit: SpecEdit }) {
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
              d.scene.terrain =
                e.target.value === "layout" ? { type: "layout", grid: [[{ type: "Flat" }]] } : { type: "plane" };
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
          <div
            className="terrain-grid"
            style={{ gridTemplateColumns: `repeat(${Math.max(...grid.map((r) => r.length), 1)}, 1fr) auto` }}
          >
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
                <button
                  className="icon-button"
                  title="Add a cell to this row"
                  onClick={() => setGrid((g) => void g[x].push({ type: "Flat" }))}
                >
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
                <select
                  className="input"
                  value={String(selected.type)}
                  onChange={(e) => setGrid((g) => void (g[cell[0]][cell[1]] = { type: e.target.value }))}
                >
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

function TrainingInspector({ spec, edit }: { spec: SpecData; edit: SpecEdit }) {
  const training = spec.training ?? {};
  const { cfg, ...rest } = training;
  const shown = JSON.stringify(cfg ?? {}, null, 2);
  const [draft, setDraft] = useState(shown);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setDraft(shown), [shown]);

  return (
    <InspectorSection
      title="Training"
      doc="How the studio trains it, with rsl_rl's OnPolicyRunner. The launch form can change the number of environments and iterations for one run."
    >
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
          // Left as it was, so there's nothing to save or undo
          if (draft === shown) {
            setError(null);
            return;
          }
          try {
            const parsed = JSON.parse(draft);
            setError(null);
            edit((d) => void (d.training = { ...(d.training ?? {}), cfg: parsed }));
          } catch (e) {
            setError(errorMessage(e));
          }
        }}
      />
      {error && <p className="bad small">Not saved, it isn't JSON: {error}</p>}
    </InspectorSection>
  );
}
