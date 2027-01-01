// Which arguments of a class a form shows
import type { ParamInfo } from "../shared/api";
import { isNullType } from "../shared/schemas";

/** Settings people almost never change. The form leaves them out, and a spec that sets them keeps its values. */
const NOT_SHOWN = new Set(["logging_enabled", "logging_tag"]);

/** Arguments to hide when the class also takes one of these instead, which gives it the same thing */
const REPLACED_BY: Record<string, string[]> = {
  entity: ["actuator_manager"],
  dofs_idx: ["actuator_manager"],
};

/** Whether a form offers an argument that isn't set. */
function isOffered(name: string, params: Record<string, ParamInfo>): boolean {
  const param = params[name];
  if (param.deprecated) return false;
  const isReplaced = REPLACED_BY[name]?.some((replacement) => replacement in params);
  if (isReplaced) return false;
  // Code passes tensors, like a command manager's command. They are hard to type, so an optional
  // one is shown only once it's set.
  const variants = param.schema.anyOf ?? [param.schema];
  const isOnlyTensor = variants.every((variant) => variant["x-tensor"] || isNullType(variant));
  return param.required || !isOnlyTensor;
}

/** The names of the arguments a form has rows for: the ones that are set, and the ones it offers. */
export const shownParams = (params: Record<string, ParamInfo>, args: Record<string, unknown>): string[] =>
  Object.keys(params).filter((name) => !NOT_SHOWN.has(name) && (name in args || isOffered(name, params)));
