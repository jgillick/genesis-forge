import { ParamsForm } from "./ParamsForm";
import type { FieldProps } from "./fieldProps";
import type { ParamInfo } from "../shared/api";
import { isPlainObject } from "../shared/json";

/** A dict with fixed keys (a TypedDict), as a form with the required keys first. */
export function ObjectField({ schema, value, onChange, path }: FieldProps) {
  const args = isPlainObject(value) ? value : {};
  const properties = schema.properties ?? {};
  const requiredKeys = schema.required ?? [];
  const holdsFunction = Boolean(properties.fn);

  const params: [string, ParamInfo][] = [];
  for (const [name, property] of Object.entries(properties)) {
    // A function's arguments belong in `fn`, so the deprecated `params` key isn't offered
    if (name === "params" && holdsFunction) continue;
    const required = requiredKeys.includes(name);
    params.push([name, { required, schema: property, deprecated: property.deprecated }]);
  }
  params.sort(([, first], [, second]) => Number(second.required) - Number(first.required));

  return <ParamsForm params={Object.fromEntries(params)} args={args} onChange={onChange} path={path} />;
}
