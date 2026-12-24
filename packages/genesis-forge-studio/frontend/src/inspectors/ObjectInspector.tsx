// The settings of a group of objects in the scene, like obstacles: shape, count, start position and colors
import { OBJECT_SHAPES, ObjectData, ObjectShape, ParamInfo, Schema } from "../shared/api";
import type { InspectorProps } from "./Inspectors";
import { RenameInput, Row } from "../forms/inputs";
import { ParamsForm, Problems } from "../forms/SchemaForm";
import { countRefs, filterKeys, nameProblem, objectsLabel, renameKey, renameRefs, vector } from "../shared/spec";

// The server checks that sizes are positive and the count is at least one
const NUMBER_SCHEMA: Schema = { type: "number" };

const DEFAULT_SHAPE: ObjectShape = "Box";

/** Every setting an object can have, with the server's defaults, in the form ParamsForm takes. */
const OBJECT_PARAMS: Record<string, ParamInfo> = {
  shape: { required: false, schema: { enum: Object.keys(OBJECT_SHAPES) }, default: DEFAULT_SHAPE },
  size: { required: false, schema: vector(3), default: [0.1, 0.1, 0.1], doc: "Length, width and height, in metres." },
  radius: { required: false, schema: NUMBER_SCHEMA, default: 0.05, doc: "In metres." },
  height: { required: false, schema: NUMBER_SCHEMA, default: 0.1, doc: "In metres." },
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

/** The settings that only some shapes take */
const SIZE_PARAMS: string[] = Object.values(OBJECT_SHAPES).flat();

/** The settings a shape takes: its own sizes, and the settings every shape has. */
function paramsFor(shape: ObjectShape): Record<string, ParamInfo> {
  const ownSizes: readonly string[] = OBJECT_SHAPES[shape];
  return filterKeys(OBJECT_PARAMS, (name) => !SIZE_PARAMS.includes(name) || ownSizes.includes(name));
}

/** The gray a new color starts as: red, green, blue and alpha, from 0 to 1 */
const NEW_COLOR = [0.6, 0.6, 0.6, 1];
/** The highest value of a channel in a "#rrggbb" color */
const MAX_BYTE = 255;
/** Where red, green and blue start in a "#rrggbb" color */
const HEX_CHANNEL_STARTS = [1, 3, 5];
/** Rounds a channel to three decimals, so the spec doesn't fill up with digits */
const CHANNEL_PRECISION = 1000;

/** A color channel from 0 to 1 as two hex digits. */
function channelToHex(channel: number): string {
  const clamped = Math.min(1, Math.max(0, channel));
  const byte = Math.round(clamped * MAX_BYTE);
  return byte.toString(16).padStart(2, "0");
}

/** An RGBA color, from 0 to 1, as the "#rrggbb" a color input takes. Leaves out the alpha. */
function toHex(color: number[]): string {
  const channels = color.slice(0, 3).map(channelToHex);
  return `#${channels.join("")}`;
}

/** The "#rrggbb" of a color input as an RGBA color, from 0 to 1. */
function fromHex(hex: string, alpha: number): number[] {
  const channels = HEX_CHANNEL_STARTS.map((start) => {
    const byte = parseInt(hex.slice(start, start + 2), 16);
    return Math.round((byte / MAX_BYTE) * CHANNEL_PRECISION) / CHANNEL_PRECISION;
  });
  return [...channels, alpha];
}

export function ObjectInspector({ spec, edit, onSelect, name }: InspectorProps & { name: string }) {
  const objects = spec.scene.objects?.[name];
  if (!objects) return <p className="muted inspector-empty">There's no object '{name}' any more.</p>;

  const path = `scene.objects.${name}`;
  const refId = `objects.${name}`;
  const { colors = [], ...settings } = objects;

  const editObjects = (change: (draft: ObjectData) => void) =>
    edit((specDraft) => {
      const draft = specDraft.scene.objects?.[name];
      if (draft) change(draft);
    });

  const setColors = (newColors: number[][]) =>
    editObjects((draft) => {
      if (newColors.length) draft.colors = newColors;
      else delete draft.colors;
    });

  const setSettings = (args: Record<string, unknown>) =>
    editObjects((draft) => {
      const shape = (args.shape ?? DEFAULT_SHAPE) as ObjectShape;
      // After a change of shape, drop the old shape's sizes. The server refuses sizes the new shape doesn't take.
      const shapeParams = paramsFor(shape);
      const kept = filterKeys(args, (key) => key in shapeParams);
      // Clear every setting first, so the ones left out of `args` are unset
      for (const key of Object.keys(draft)) delete draft[key as keyof ObjectData];
      Object.assign(draft, kept, colors.length ? { colors } : {});
    });

  const rename = (newName: string) => {
    const problem = nameProblem(newName, Object.keys(spec.scene.objects ?? {}));
    if (problem) return problem;
    edit((draft) => {
      draft.scene.objects = renameKey(draft.scene.objects ?? {}, name, newName);
      draft.managers = renameRefs(draft.managers, refId, `objects.${newName}`);
    });
    onSelect({ kind: "object", name: newName });
    return null;
  };

  const remove = () => {
    const refCount = spec.managers.reduce((total, manager) => total + countRefs(manager.args, refId), 0);
    const question = `${refCount} argument${refCount > 1 ? "s" : ""} point to these objects. Remove them anyway?`;
    const isConfirmed = refCount === 0 || confirm(question);
    if (!isConfirmed) return;
    edit((draft) => {
      delete draft.scene.objects?.[name];
    });
    onSelect(null);
  };

  return (
    <div className="inspector-body">
      <header className="inspector-head">
        <span className="kind">objects</span>
        <h2>{name}</h2>
        <p className="doc">
          {objectsLabel(objects)} in the scene. Managers take them as <span className="mono">{refId}</span>: a list of
          them, or the one object of a group of one. Give an event this group as its entity, like a reset that scatters
          them, and it runs once for each.
        </p>
      </header>
      <Problems path={path} />
      <Row label="name" hint={`Managers refer to it as ${refId}`}>
        <RenameInput value={name} onRename={rename} />
      </Row>
      <ParamsForm params={paramsFor(objects.shape)} args={settings} path={path} onChange={setSettings} />
      <h4>Colors</h4>
      <p className="doc">Given to the objects in turn. With none, they're Genesis's own gray.</p>
      <div className="object-colors">
        {colors.map((color, index) => (
          <span key={index} className="object-color">
            <input
              type="color"
              value={toHex(color)}
              aria-label={`Color ${index + 1}`}
              onChange={(event) => {
                const alpha = color[3] ?? 1;
                const newColor = fromHex(event.target.value, alpha);
                setColors(colors.map((other, otherIndex) => (otherIndex === index ? newColor : other)));
              }}
            />
            <button
              className="icon-button"
              aria-label={`Remove color ${index + 1}`}
              title="Remove this color"
              onClick={() => setColors(colors.filter((_, otherIndex) => otherIndex !== index))}
            >
              ×
            </button>
          </span>
        ))}
        <button className="button secondary" onClick={() => setColors([...colors, NEW_COLOR])}>
          + Add a color
        </button>
      </div>
      <Problems path={`${path}.colors`} />
      <div className="inspector-foot">
        <button className="button danger" onClick={remove}>
          Remove {name}
        </button>
      </div>
    </div>
  );
}
