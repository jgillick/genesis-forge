// The settings of a group of objects, by shape
import type { ObjectShape, ParamInfo, Registry, Schema } from "../shared/api";
import { filterKeys } from "../shared/json";
import { vector } from "../shared/schemas";
import { withDefaults } from "./sceneParams";

// The server checks that sizes are positive and the count is at least one
const NUMBER_SCHEMA: Schema = { type: "number" };

/** Every setting an object can have, in the form ParamsForm takes. */
const OBJECT_PARAMS: Record<string, ParamInfo> = {
  shape: { required: false, schema: { enum: ["Box", "Sphere", "Cylinder"] satisfies ObjectShape[] } },
  size: { required: false, schema: vector(3), doc: "Length, width and height, in metres." },
  radius: { required: false, schema: NUMBER_SCHEMA, doc: "In metres." },
  height: { required: false, schema: NUMBER_SCHEMA, doc: "In metres." },
  count: { required: false, schema: { type: "integer" } },
  pos: {
    required: false,
    schema: { anyOf: [vector(3), { type: "null" }], "x-none-label": "A metre in front of the robot" },
    doc: "Where the first one starts. The rest start in a row behind it, until an event moves them.",
  },
  fixed: {
    required: false,
    schema: { type: "boolean" },
    doc: "Held in place, rather than pushed around by what hits it.",
  },
};

/**
 * The settings a shape takes: its own sizes, and the settings every shape has. Until the catalog
 * has loaded, that's every setting.
 */
export function paramsFor(shape: ObjectShape, registry: Registry | null): Record<string, ParamInfo> {
  const shapes = registry?.object_shapes ?? [];
  const allSizes = shapes.flatMap((info) => info.sizes);
  const ownSizes = shapes.find((info) => info.name === shape)?.sizes ?? [];
  const params = filterKeys(OBJECT_PARAMS, (name) => !allSizes.includes(name) || ownSizes.includes(name));
  return withDefaults(params, registry?.defaults.object);
}
