import { useContext } from "react";
import { FUNCTION_KINDS } from "../code/templates";
import { DocText } from "./DocText";
import { FnPicker } from "./FnPicker";
import { ParamsForm } from "./ParamsForm";
import { Row } from "./Row";
import type { PartFieldProps } from "./fieldProps";
import { FormContext, WRITE_YOUR_OWN } from "./formContext";
import { paramsInSpec } from "./paramsInSpec";
import { filterKeys, isPlainObject, tagOf } from "../shared/json";
import { moduleOf } from "../shared/words";

/** An MDP function, picked from the ones of its category, and its arguments. */
export function FnField({
  category,
  value,
  onChange,
  path,
  flat = false,
}: PartFieldProps & {
  category: string;
  /** Show the function as a labelled row, and its arguments as rows below it */
  flat?: boolean;
}) {
  const { registry, managers, code } = useContext(FormContext);
  const fnValue = isPlainObject(value) ? value : {};
  const isCode = tagOf(fnValue) === "$code";
  if (isCode) {
    return (
      <div className="code-value" title="Python that the builder can't edit">
        <span className="kind">code</span> <span className="mono">{String(fnValue.$code)}</span>
      </div>
    );
  }

  const name = String(fnValue.$fn ?? "");
  const args = isPlainObject(fnValue.args) ? fnValue.args : {};
  const info = registry?.functions[name];
  const hasParams = info !== undefined && Object.keys(info.params).length > 0;

  // A function without arguments has no `args` key
  const setArgs = (newArgs: Record<string, unknown>) => {
    const hasArgs = Object.keys(newArgs).length > 0;
    onChange(hasArgs ? { ...fnValue, args: newArgs } : { $fn: name });
  };
  const pickFunction = (newName: string) => {
    // Keep the arguments that the new function also takes
    const newParams = registry?.functions[newName]?.params ?? {};
    const keptArgs = filterKeys(args, (key) => key in newParams);
    const hasArgs = Object.keys(keptArgs).length > 0;
    onChange(hasArgs ? { $fn: newName, args: keptArgs } : { $fn: newName });
  };

  // You can write your own function only for the kinds that have a template
  const kind = FUNCTION_KINDS[category];
  const module = moduleOf(name);
  const isYours = Boolean(code?.modules.includes(module));
  const writeNew = () => {
    if (kind) code?.open({ module: kind.module, category, create: true, onUse: pickFunction });
  };

  const picker = (
    <>
      <div className="fn-pick">
        <FnPicker
          category={category}
          value={name}
          placeholder="Pick a function…"
          onPick={(choice) => (choice === WRITE_YOUR_OWN ? writeNew() : pickFunction(choice))}
        />
        {isYours && kind && (
          <button
            className="button secondary"
            title={`Edit ${module}.py`}
            onClick={() => code?.open({ module, category, fn: name, args, onUse: pickFunction })}
          >
            Edit code
          </button>
        )}
      </div>
      {info?.doc && <DocText text={info.doc} />}
    </>
  );
  const argsForm = hasParams && (
    <ParamsForm
      params={paramsInSpec(info, args, managers, registry)}
      args={args}
      path={`${path}.args`}
      onChange={setArgs}
    />
  );
  if (flat) {
    return (
      <>
        <Row label="function">{picker}</Row>
        {argsForm && <div className="fn-args">{argsForm}</div>}
      </>
    );
  }
  return (
    <div className="fn-field">
      {picker}
      {argsForm}
    </div>
  );
}
