import { useContext } from "react";
import { ParamsForm } from "./ParamsForm";
import type { PartFieldProps } from "./fieldProps";
import { FormContext, useFieldLabel } from "./formContext";
import { filterKeys, isPlainObject } from "../shared/json";
import { fitsRef } from "../shared/refs";

/**
 * A $ref, picked from the things in the spec that fit, with a button that goes to the one picked.
 * A manager's condition, like the velocity command's when_stopped, has its arguments below.
 */
export function RefField({
  allowed,
  value,
  onChange,
  path,
}: PartFieldProps & {
  /** The classes the $ref may point to. Empty allows any. */
  allowed: string[];
}) {
  const { targets, open } = useContext(FormContext);
  const label = useFieldLabel();
  const refValue = isPlainObject(value) ? value : {};
  const currentId = String(refValue.$ref ?? "");
  const args = isPlainObject(refValue.args) ? refValue.args : {};
  const fitting = targets.filter((target) => fitsRef(target, allowed));
  const paramsOf = (id: string) => targets.find((target) => target.id === id)?.params ?? {};
  const params = paramsOf(currentId);
  const isMissing = currentId !== "" && !targets.some((target) => target.id === currentId);

  // A $ref without arguments has no `args` key
  const setRef = (id: string, newArgs: Record<string, unknown>) => {
    const hasArgs = Object.keys(newArgs).length > 0;
    onChange(hasArgs ? { $ref: id, args: newArgs } : { $ref: id });
  };
  const pick = (id: string) => {
    // Keep the arguments that the new one also takes
    const newParams = paramsOf(id);
    setRef(
      id,
      filterKeys(args, (key) => key in newParams),
    );
  };
  const select = (
    <select className="input ref" aria-label={label} value={currentId} onChange={(event) => pick(event.target.value)}>
      {!currentId && <option value="">Pick one…</option>}
      {isMissing && <option value={currentId}>{currentId} (missing)</option>}
      {fitting.map((target) => (
        <option key={target.id} value={target.id}>
          → {target.label ?? target.id}
          {target.about && ` · ${target.about}`}
        </option>
      ))}
    </select>
  );
  const canOpen = open && currentId && !isMissing;
  const picker = canOpen ? (
    <div className="ref-field">
      {select}
      <button
        className="icon-button"
        title={`Go to ${currentId}`}
        aria-label={`Go to ${currentId}`}
        onClick={() => open(currentId)}
      >
        ↗
      </button>
    </div>
  ) : (
    select
  );
  const hasArgsForm = Object.keys({ ...params, ...args }).length > 0;
  if (!hasArgsForm) return picker;
  return (
    <div className="fn-field">
      {picker}
      <ParamsForm
        params={params}
        args={args}
        path={`${path}.args`}
        onChange={(newArgs) => setRef(currentId, newArgs)}
      />
    </div>
  );
}
