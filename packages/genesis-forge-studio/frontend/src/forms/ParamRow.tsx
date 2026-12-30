import { useContext, useEffect, useRef } from "react";
import { Problems } from "./Problems";
import { ValueField } from "./ValueField";
import { FieldLabelContext, FormContext } from "./formContext";
import type { ParamInfo } from "../shared/api";
import { filterKeys } from "../shared/json";
import { defaultFor } from "../shared/schemas";
import { humanize } from "../shared/words";

/** The button in place of a setting that isn't set. It shows the default, and sets the value. */
function UnsetValue({ param, label, onSet }: { param: ParamInfo; label: string; onSet: (value: unknown) => void }) {
  const { registry, targets } = useContext(FormContext);
  const hasDefault = hasDefaultValue(param);
  const defaultText = hasDefault ? JSON.stringify(param.default) : "not set";
  const setStartValue = () =>
    onSet(hasDefault ? structuredClone(param.default) : defaultFor(param.schema, registry, targets));
  return (
    <button
      className="unset-value"
      title="Set it"
      aria-label={param.required ? `Set ${label}, required` : `Set ${label}, default ${defaultText}`}
      onClick={setStartValue}
    >
      {param.required ? (
        <span className="bad">required, click to set</span>
      ) : (
        <>
          <span className="mono">{defaultText}</span>
          <span className="muted"> · default</span>
        </>
      )}
    </button>
  );
}

/** Whether an argument has a default other than None. */
const hasDefaultValue = (param: ParamInfo) => param.default !== undefined && param.default !== null;

/** One argument of a class: its name, and its value or a button to set it. */
export function ParamRow({
  name,
  param,
  args,
  onChange,
  path,
}: {
  name: string;
  param: ParamInfo;
  /** All the arguments that are set, which `onChange` gets a changed copy of */
  args: Record<string, unknown>;
  onChange: (args: Record<string, unknown>) => void;
  /** Where the server reports this argument's problems */
  path: string;
}) {
  const { shownSetting } = useContext(FormContext);
  const isSearchedFor = shownSetting === path;
  const row = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (isSearchedFor) row.current?.scrollIntoView({ block: "center" });
  }, [isSearchedFor]);
  const label = humanize(name);
  const isSet = name in args;
  const setArg = (value: unknown) => onChange({ ...args, [name]: value });
  const unsetArg = () => onChange(filterKeys(args, (key) => key !== name));

  return (
    <div ref={row} className={`param${isSet ? "" : " unset"}${isSearchedFor ? " found" : ""}`}>
      <div
        className={`param-name${param.doc ? " documented" : ""}`}
        title={param.doc ? `${name}: ${param.doc.replace(/`/g, "")}` : name}
      >
        <span>{label}</span>
        {param.required && (
          <span className="required" title="Required">
            *
          </span>
        )}
        {param.deprecated && (
          <span className="deprecated" title={param.doc ?? "On its way out"}>
            deprecated
          </span>
        )}
      </div>
      <div className="param-value">
        {isSet ? (
          <div className="param-row">
            <div className="param-control">
              <FieldLabelContext.Provider value={label}>
                <ValueField
                  schema={param.schema}
                  offerNone={hasDefaultValue(param)}
                  value={args[name]}
                  onChange={setArg}
                  path={path}
                />
              </FieldLabelContext.Provider>
            </div>
            {param.required ? (
              // Takes the button's place, so this field is as wide as the others
              <span className="icon-slot" />
            ) : (
              <button
                className="icon-button"
                title="Back to the default"
                aria-label={`Set ${label} back to the default`}
                onClick={unsetArg}
              >
                ×
              </button>
            )}
          </div>
        ) : (
          <UnsetValue param={param} label={label} onSet={setArg} />
        )}
        <Problems path={path} />
      </div>
    </div>
  );
}
