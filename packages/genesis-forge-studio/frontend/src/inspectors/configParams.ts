import type { ParamInfo, Schema } from "../shared/api";
import { mapValues } from "../shared/json";

/** The schema that a value of a config fits, by its type. An empty schema takes any JSON. */
function schemaOf(value: unknown): Schema {
  switch (typeof value) {
    case "number":
      return { type: "number" };
    case "boolean":
      return { type: "boolean" };
    case "string":
      return { type: "string" };
    default:
      return {};
  }
}

/** The settings a config has, as params for a form. Nothing describes rsl_rl's, so they come from the values. */
export const configParams = (config: Record<string, unknown>): Record<string, ParamInfo> =>
  mapValues(config, (value) => ({ required: false, schema: schemaOf(value) }));
