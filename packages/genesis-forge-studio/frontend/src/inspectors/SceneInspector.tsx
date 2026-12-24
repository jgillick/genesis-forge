// The scene's own settings: the robot, terrain, camera, simulation, training and imports
import { FormEvent, Fragment, MutableRefObject, ReactNode, useContext, useEffect, useState } from "react";
import { errorMessage, ParamInfo, Registry, Schema, SpecData } from "../shared/api";
import { RobotPicker } from "./RobotPicker";
import type { CameraPlacement, ViewHandle } from "../robot/view";
import { FormContext } from "../forms/formContext";
import { NO_AUTOFILL, Row } from "../forms/inputs";
import { FUNCTION_KINDS } from "../code/templates";
import type { Posing } from "../robot/PosePanel";
import { ParamsForm, Problems, ValueField } from "../forms/SchemaForm";
import type { ScenePart } from "../builder/selection";
import { vector } from "../shared/spec";
import type { SpecEdit } from "../builder/useSpecHistory";

// Accepts any object. The server checks what's in it.
const ANY_OBJECT_SCHEMA: Schema = { type: "object" };

/**
 * The settings of a scene that the registry doesn't describe, as params so ParamsForm can show them.
 * The defaults match the dataclasses in genesis_forge/spec/schema.py. RobotPicker sets the robot's
 * file and morph, so they aren't listed here.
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
  // rsl_rl is the only runner. List it so the form shows it as a known setting.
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

/** Genesis's own options, by the scene key that holds them, with the class each comes from. */
const GENESIS_OPTIONS = [
  {
    key: "sim",
    className: "SimOptions",
    title: "Simulator",
    doc: "How Genesis steps the world: substeps, gravity and the floor.",
  },
  {
    key: "rigid",
    className: "RigidOptions",
    title: "Rigid solver",
    doc: "How Genesis solves collisions, contacts and joint limits.",
  },
] as const;

// Decimal places a camera placed from the 3D view keeps, in metres
const CAMERA_PLACES = 3;
const roundPlacement = (position: number[]) => position.map((metres) => Number(metres.toFixed(CAMERA_PLACES)));

/** The spec's camera, with the default for each setting the spec leaves out. */
function cameraPlacement(camera: SpecData["scene"]["camera"]): CameraPlacement {
  const defaults = Object.fromEntries(Object.entries(CAMERA_PARAMS).map(([name, param]) => [name, param.default]));
  return { ...defaults, ...camera } as unknown as CameraPlacement;
}

/** The subterrain a new cell of the terrain grid starts as. */
const newCell = (): Record<string, unknown> => ({ type: "Flat" });

interface SceneInspectorProps {
  part: ScenePart;
  experimentId: string;
  spec: SpecData;
  registry: Registry | null;
  edit: SpecEdit;
  posing: Posing;
  /** Moves the 3D view to the spec's camera, and reads where the 3D view is */
  view: MutableRefObject<ViewHandle | null>;
}

export function SceneInspector({ experimentId, spec, registry, edit, posing, part, view }: SceneInspectorProps) {
  switch (part) {
    case "robot": {
      // RobotPicker sets the file and morph, and the options have a form of their own. Leave them
      // out of the placement form, which would list them as settings it doesn't know.
      const { file, morph, options = {}, ...placement } = spec.scene.robot;
      const morphInfo = registry?.morphs?.[morph];
      const setOptions = (value: unknown) =>
        edit((draft) => {
          draft.scene.robot.options = value as Record<string, unknown>;
        });
      return (
        <InspectorSection title="Robot" doc="One of Genesis's own robots, or your own URDF or MJCF file.">
          <RobotPicker
            experimentId={experimentId}
            robot={spec.scene.robot}
            onPick={(robot) => {
              // The height of the last robot is rarely right for a new one
              if (robot.file !== file) posing.placeOnGround();
              edit((draft) => {
                draft.scene.robot = robot;
              });
            }}
          />
          <ParamsForm
            params={ROBOT_PARAMS}
            args={placement}
            path="scene.robot"
            onChange={(args) =>
              edit((draft) => {
                draft.scene.robot = { file, morph, options, ...args };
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
            <ValueField schema={ANY_OBJECT_SCHEMA} value={options} onChange={setOptions} path="scene.robot.options" />
          )}
        </InspectorSection>
      );
    }
    case "terrain":
      return <TerrainInspector spec={spec} registry={registry} edit={edit} />;
    case "camera": {
      const { camera } = spec.scene;
      const recordsVideos = camera !== null;
      const takeCurrentView = () => {
        const current = view.current?.current();
        if (!current) return;
        const placement = { pos: roundPlacement(current.pos), lookat: roundPlacement(current.lookat) };
        edit((draft) => {
          draft.scene.camera = { ...draft.scene.camera, ...placement };
        });
      };
      return (
        <InspectorSection title="Camera" doc="Records the training videos. With it off, no videos are recorded.">
          <label className="toggle">
            <input
              type="checkbox"
              checked={recordsVideos}
              onChange={(event) =>
                edit((draft) => {
                  draft.scene.camera = event.target.checked ? {} : null;
                })
              }
            />
            Record videos
          </label>
          {recordsVideos && (
            <div className="row-actions">
              <button
                className="button secondary"
                title="Move the 3D view to where this camera is, framing what it records"
                onClick={() => view.current?.lookThrough(cameraPlacement(camera))}
              >
                Look through it
              </button>
              <button
                className="button secondary"
                title="Put the camera where the 3D view is, looking at what it looks at"
                onClick={takeCurrentView}
              >
                Use current view
              </button>
            </div>
          )}
          {recordsVideos && (
            <ParamsForm
              params={CAMERA_PARAMS}
              args={camera ?? {}}
              path="scene.camera"
              onChange={(settings) =>
                edit((draft) => {
                  draft.scene.camera = settings;
                })
              }
            />
          )}
        </InspectorSection>
      );
    }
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
              edit((draft) => {
                draft.env = env;
              })
            }
          />
          {GENESIS_OPTIONS.map(({ key, className, title, doc }) => {
            const options = registry?.options?.[key];
            const setOptions = (value: Record<string, unknown>) =>
              edit((draft) => {
                draft.scene[key] = value;
              });
            return (
              <Fragment key={key}>
                <h4 title={`gs.options.${className}`}>{title}</h4>
                <p className="doc">{doc}</p>
                {options ? (
                  <ParamsForm
                    params={options.params}
                    args={spec.scene[key] ?? {}}
                    path={`scene.${key}`}
                    onChange={setOptions}
                  />
                ) : (
                  // Without a description of the options, edit them as keys and values
                  <ValueField
                    schema={ANY_OBJECT_SCHEMA}
                    value={spec.scene[key] ?? {}}
                    onChange={(value) => setOptions(value as Record<string, unknown>)}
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
 * Your own code. The studio writes and imports the modules next to the spec itself. Modules from
 * elsewhere, like a package of your own, are imported by name.
 */
function YourCode({ spec, registry, edit }: { spec: SpecData; registry: Registry | null; edit: SpecEdit }) {
  const { code } = useContext(FormContext);
  const [typed, setTyped] = useState("");
  const imports = spec.imports ?? [];
  const own = code?.modules ?? [];
  const elsewhere = imports.filter((module) => !own.includes(module));
  const functionsIn = (module: string) =>
    Object.entries(registry?.functions ?? {}).filter(([name]) => name.startsWith(`${module}.`));

  /** The kind of function a module holds, which picks the help the code editor opens with. */
  const kindOf = (module: string): string => {
    const [firstFunction] = functionsIn(module);
    if (firstFunction) return firstFunction[1].category;
    const kindOfNewModule = Object.keys(FUNCTION_KINDS).find((kind) => FUNCTION_KINDS[kind].module === module);
    return kindOfNewModule ?? "reward";
  };

  /** A module's functions as text, like "upright (reward), wobble". */
  const functionsLabel = (module: string): string => {
    const labels = functionsIn(module).map(([fullName, info]) => {
      const name = fullName.slice(module.length + 1);
      return info.category === "any" ? name : `${name} (${info.category})`;
    });
    return labels.length ? labels.join(", ") : "No functions in it yet.";
  };

  const setImports = (next: string[]) =>
    edit((draft) => {
      draft.imports = next;
    });
  const addTyped = (event: FormEvent) => {
    event.preventDefault();
    const module = typed.trim();
    const isNew = module !== "" && !imports.includes(module);
    if (isNew) setImports([...imports, module]);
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
          {own.map((module) => (
            <li key={module}>
              <div className="code-module-head">
                <span className="mono">{module}.py</span>
                {!imports.includes(module) && (
                  <button
                    className="link"
                    title="It's not in the spec's imports, so what's in it can't be picked"
                    onClick={() => setImports([...imports, module])}
                  >
                    Import it
                  </button>
                )}
                <button className="button ghost" onClick={() => code?.open({ module, category: kindOf(module) })}>
                  Open
                </button>
              </div>
              <p className="muted small">{functionsLabel(module)}</p>
            </li>
          ))}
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
                onClick={() => setImports(imports.filter((imported) => imported !== module))}
              >
                ×
              </button>
            </li>
          ))}
        </ul>
      )}
      <form className="code-import" onSubmit={addTyped}>
        <input
          className="input mono"
          value={typed}
          onChange={(event) => setTyped(event.target.value)}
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

/** The heading every part of the scene's settings starts with, then the settings. */
function InspectorSection({ title, doc, children }: { title: string; doc: string; children: ReactNode }) {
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

/** The kind of terrain, and for a grid, its cells and the settings of the selected cell. */
function TerrainInspector({ spec, registry, edit }: { spec: SpecData; registry: Registry | null; edit: SpecEdit }) {
  const { terrain } = spec.scene;
  const grid = terrain.grid ?? [];
  const [[selectedRow, selectedColumn], setSelectedCell] = useState<[number, number]>([0, 0]);
  const selected = grid[selectedRow]?.[selectedColumn];
  const selectedName = `grid[${selectedRow}][${selectedColumn}]`;
  const { type: selectedType, ...selectedArgs } = selected ?? {};
  const subterrain = registry?.subterrains[String(selectedType)];
  const columnCount = Math.max(...grid.map((row) => row.length), 1);
  const cellCount = grid.flat().length;

  const editGrid = (change: (draftGrid: Record<string, unknown>[][]) => void) =>
    edit((draft) => {
      change(draft.scene.terrain.grid!);
    });
  const setSelected = (cell: Record<string, unknown>) =>
    editGrid((draftGrid) => {
      draftGrid[selectedRow][selectedColumn] = cell;
    });
  const removeSelected = () => {
    editGrid((draftGrid) => {
      draftGrid[selectedRow].splice(selectedColumn, 1);
      if (!draftGrid[selectedRow].length) draftGrid.splice(selectedRow, 1);
    });
    setSelectedCell([0, 0]);
  };

  return (
    <InspectorSection title="Terrain" doc="A flat plane, or a grid of subterrains laid out by TerrainLayout.">
      <Row label="type">
        <select
          className="input"
          aria-label="Terrain type"
          value={terrain.type}
          onChange={(event) =>
            edit((draft) => {
              draft.scene.terrain =
                event.target.value === "layout" ? { type: "layout", grid: [[newCell()]] } : { type: "plane" };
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
          <div className="terrain-grid" style={{ gridTemplateColumns: `repeat(${columnCount}, 1fr) auto` }}>
            {grid.map((row, rowIndex) => (
              <div key={rowIndex} className="terrain-row" style={{ display: "contents" }}>
                {row.map((cell, columnIndex) => {
                  const isSelected = rowIndex === selectedRow && columnIndex === selectedColumn;
                  return (
                    <button
                      key={columnIndex}
                      className={`terrain-cell${isSelected ? " selected" : ""}`}
                      aria-current={isSelected}
                      onClick={() => setSelectedCell([rowIndex, columnIndex])}
                      title={`grid[${rowIndex}][${columnIndex}]`}
                    >
                      {String(cell.type)}
                    </button>
                  );
                })}
                <button
                  className="icon-button"
                  aria-label={`Add a cell to grid[${rowIndex}]`}
                  title="Add a cell to this row"
                  onClick={() =>
                    editGrid((draftGrid) => {
                      draftGrid[rowIndex].push(newCell());
                    })
                  }
                >
                  +
                </button>
              </div>
            ))}
          </div>
          <div className="row-actions">
            <button
              className="add-button"
              onClick={() =>
                editGrid((draftGrid) => {
                  draftGrid.push([newCell()]);
                })
              }
            >
              + Add a row
            </button>
            {selected && cellCount > 1 && (
              <button className="add-button" onClick={removeSelected}>
                Remove {selectedName}
              </button>
            )}
          </div>
          {selected && (
            <>
              <h4>{selectedName}</h4>
              <Row label="type">
                <select
                  className="input"
                  aria-label={`Type of ${selectedName}`}
                  value={String(selectedType)}
                  onChange={(event) => setSelected({ type: event.target.value })}
                >
                  {Object.keys(registry?.subterrains ?? {}).map((name) => (
                    <option key={name}>{name}</option>
                  ))}
                </select>
              </Row>
              {subterrain && (
                <ParamsForm
                  params={subterrain.params}
                  args={selectedArgs}
                  path={`scene.terrain.${selectedName}`}
                  onChange={(args) => setSelected({ type: selectedType, ...args })}
                />
              )}
            </>
          )}
          <h4>TerrainLayout options</h4>
          <ValueField
            schema={ANY_OBJECT_SCHEMA}
            value={terrain.options ?? {}}
            onChange={(options) =>
              edit((draft) => {
                draft.scene.terrain.options = options as Record<string, unknown>;
              })
            }
            path="scene.terrain.options"
          />
        </>
      )}
    </InspectorSection>
  );
}

/** How a spec trains: the runner's settings, and the runner's own config as JSON. */
function TrainingInspector({ spec, edit }: { spec: SpecData; edit: SpecEdit }) {
  const { cfg, ...settings } = spec.training ?? {};
  const savedConfig = JSON.stringify(cfg ?? {}, null, 2);
  const [configText, setConfigText] = useState(savedConfig);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setConfigText(savedConfig), [savedConfig]);

  const saveConfig = () => {
    // Without a change there's nothing to save, and no step to undo
    if (configText === savedConfig) {
      setError(null);
      return;
    }
    try {
      const parsed = JSON.parse(configText);
      setError(null);
      edit((draft) => {
        draft.training = { ...(draft.training ?? {}), cfg: parsed };
      });
    } catch (caught) {
      setError(errorMessage(caught));
    }
  };

  return (
    <InspectorSection
      title="Training"
      doc="How the studio trains it, with rsl_rl's OnPolicyRunner. The launch form can change the number of environments and iterations for one run."
    >
      <ParamsForm
        params={TRAINING_PARAMS}
        args={settings}
        path="training"
        onChange={(next) =>
          edit((draft) => {
            draft.training = cfg === undefined ? next : { ...next, cfg };
          })
        }
      />
      <h4>Runner config</h4>
      <textarea
        className="input mono cfg"
        aria-label="Runner config"
        spellCheck={false}
        value={configText}
        onChange={(event) => setConfigText(event.target.value)}
        onBlur={saveConfig}
      />
      {error && <p className="bad small">Not saved, it isn't JSON: {error}</p>}
    </InspectorSection>
  );
}
