// A group of objects in the scene, like obstacles: its shape, how many, where they start, and their colors
import { OBJECT_SHAPES, ObjectData, ObjectShape, ParamInfo, Schema } from "./api";
import type { InspectorProps } from "./Inspectors";
import { RenameInput, Row } from "./inputs";
import { ParamsForm, Problems } from "./SchemaForm";
import { countRefs, nameProblem, objectsLabel, renameRefs, vector } from "./spec";

// The server checks that sizes are positive and the count at least one
const number: Schema = { type: "number" };

/** Every setting an object can have, as params so ParamsForm can show them, with the server's defaults. */
const OBJECT_PARAMS: Record<string, ParamInfo> = {
  shape: { required: false, schema: { enum: Object.keys(OBJECT_SHAPES) }, default: "Box" },
  size: { required: false, schema: vector(3), default: [0.1, 0.1, 0.1], doc: "Length, width and height, in metres." },
  radius: { required: false, schema: number, default: 0.05, doc: "In metres." },
  height: { required: false, schema: number, default: 0.1, doc: "In metres." },
  count: { required: false, schema: { type: "integer" }, default: 1 },
  pos: {
    required: false,
    schema: { anyOf: [vector(3), { type: "null" }], "x-none-label": "A metre in front of the robot" },
    default: null,
    doc: "Where the first one starts. The rest start in a row behind it, until an event moves them.",
  },
  fixed: {
    required: false,
    schema: { type: "boolean" },
    default: false,
    doc: "Held in place, rather than pushed around by what hits it.",
  },
};

/** The settings a shape takes: its own sizes, and the rest. */
const paramsFor = (shape: ObjectShape) =>
  Object.fromEntries(
    Object.entries(OBJECT_PARAMS).filter(
      ([name]) =>
        !["size", "radius", "height"].includes(name) || (OBJECT_SHAPES[shape] as readonly string[]).includes(name),
    ),
  );

// An RGBA color, from 0 to 1, as the color input's "#rrggbb", and back
const toHex = (color: number[]) =>
  "#" +
  color
    .slice(0, 3)
    .map((v) =>
      Math.round(Math.min(1, Math.max(0, v)) * 255)
        .toString(16)
        .padStart(2, "0"),
    )
    .join("");
const fromHex = (hex: string, alpha: number) =>
  [1, 3, 5].map((i) => Math.round((parseInt(hex.slice(i, i + 2), 16) / 255) * 1000) / 1000).concat(alpha);

export function ObjectInspector({ spec, edit, onSelect, name }: InspectorProps & { name: string }) {
  const obj = spec.scene.objects?.[name];
  if (!obj) return <p className="muted inspector-empty">There's no object '{name}' any more.</p>;
  const path = `scene.objects.${name}`;
  const target = `objects.${name}`;
  const refs = spec.managers.reduce((n, m) => n + countRefs(m.args, target), 0);
  const set = (change: (o: ObjectData) => void) =>
    edit((d) => {
      change(d.scene.objects![name]);
    });
  const { colors = [], ...settings } = obj;

  const rename = (to: string) => {
    const problem = nameProblem(to, Object.keys(spec.scene.objects ?? {}));
    if (problem) return problem;
    edit((d) => {
      d.scene.objects = Object.fromEntries(
        Object.entries(d.scene.objects ?? {}).map(([k, v]) => [k === name ? to : k, v]),
      );
      d.managers = renameRefs(d.managers, target, `objects.${to}`);
    });
    onSelect({ kind: "object", name: to });
    return null;
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">objects</span>
        <h2>{name}</h2>
        <p className="doc">
          {objectsLabel(obj)} in the scene. Managers take them as <span className="mono">{target}</span>: a list of
          them, or the one object of a group of one. Give an event this group as its entity, like a reset that scatters
          them, and it runs once for each.
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as ${target}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <ParamsForm
        params={paramsFor(obj.shape)}
        args={settings}
        path={path}
        onChange={(args) =>
          set((o) => {
            const shape = (args.shape ?? "Box") as ObjectShape;
            // A size another shape takes would be an unknown option for this one
            const kept = Object.fromEntries(Object.entries(args).filter(([key]) => key in paramsFor(shape)));
            for (const key of Object.keys(o)) delete o[key as keyof ObjectData];
            Object.assign(o, kept, colors.length ? { colors } : {});
          })
        }
      />
      <h4>Colors</h4>
      <p className="doc">Given to the objects in turn. With none, they're Genesis's own gray.</p>
      <div className="object-colors">
        {colors.map((color, i) => (
          <span key={i} className="object-color">
            <input
              type="color"
              value={toHex(color)}
              aria-label={`Color ${i + 1}`}
              onChange={(e) => set((o) => void (o.colors![i] = fromHex(e.target.value, color[3] ?? 1)))}
            />
            <button
              className="icon-button"
              aria-label={`Remove color ${i + 1}`}
              title="Remove this color"
              onClick={() =>
                set((o) => {
                  o.colors!.splice(i, 1);
                  if (!o.colors!.length) delete o.colors;
                })
              }
            >
              ×
            </button>
          </span>
        ))}
        <button
          className="button secondary"
          onClick={() => set((o) => void (o.colors = [...(o.colors ?? []), [0.6, 0.6, 0.6, 1]]))}
        >
          + Add a color
        </button>
      </div>
      <Problems path={`${path}.colors`} />
      <div className="inspector-foot">
        <button
          className="button danger"
          onClick={() => {
            if (refs && !confirm(`${refs} argument${refs > 1 ? "s" : ""} point to these objects. Remove them anyway?`))
              return;
            edit((d) => {
              delete d.scene.objects![name];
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
